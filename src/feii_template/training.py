"""Training runs for the K-component Fe II basis that jaxsedfit fits.

Three steps, each resumable and each one command (see TRAINING.md):

1. :func:`run_learning`: learning-mode fits (the full line model) of one redshift slice's
   training and held-out objects, in chunks of a few spectra compiled together.
2. :func:`build_spectral_basis`: masked NMF of the training fits' rendered metal spectra
   (Fe II, Fe III, Ti II and Cr II, together called "Fe II" in jaxsedfit) into K basis
   spectra, written in the format jaxsedfit's ``FeIITemplate`` reads.
3. :func:`fit_jaxsedfit`: plain jaxsedfit fits of held-out spectra with the composite
   template and with a basis, to choose K (:func:`kselect`).

The redshift slices (:data:`SLICES`) differ only in their rest-frame range, their line
list (cut from the shipped 1150-9300 Å list) and the strong lines added to the window
rule. Which objects belong to which slice and which are held out is in
``<root>/split.json``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import C_KMS, FitSettings
from .linelist import data_path

# Strong lines added to the window rule per slice (rest Å, vacuum). The package default already
# covers Mg II, H-beta, H-gamma, H-delta and He II 4686.
_WINDOWS_UV = (1549.06, 1908.73)  # C IV, C III] (only strong lines: weak-line windows suppressed real Fe II / Ni II)
_WINDOWS_FAR_UV = (1215.67, 1240.14, 1399.8)  # Ly-alpha, N V, Si IV + O IV]
_WINDOWS_RED = (6564.61, 8500.36, 8544.44, 8664.52)  # H-alpha, Ca II triplet


@dataclass(frozen=True)
class Slice:
    """One redshift slice of the training sample."""

    name: str
    z: tuple[float, float]
    rest_range: tuple[float, float] | None  # None: the package default (2200-5900 Å, standard line list)
    extra_windows: tuple[float, ...] = ()
    sample_table: str = ""


SLICES = {
    "sliceA": Slice("sliceA", (0.05, 0.25), (2900.0, 9250.0), _WINDOWS_RED, "sliceA_sample.fits"),
    "sliceB": Slice("sliceB", (0.25, 0.45), (2510.0, 7840.0), _WINDOWS_RED[:1], "sliceB_sample.fits"),
    "bridge": Slice("bridge", (0.60, 0.75), None, (), "bridge_sample.fits bridge_sample2.fits"),
    "sliceC": Slice("sliceC", (0.90, 1.30), (1580.0, 5150.0), _WINDOWS_UV, "sliceC_sample.fits"),
    "sliceD": Slice("sliceD", (1.50, 2.20), (1230.0, 3900.0), _WINDOWS_FAR_UV + _WINDOWS_UV, "sliceD_sample.fits"),
}
CHI2_MAX = 3.5  # learning fits above this (e.g. unflagged BAL troughs) are left out of the basis
METAL_SPECIES = ("FeII", "FeIII", "TiII", "CrII", "NiII")


def load_split(root: str | Path = "training") -> dict:
    """Object lists per slice (``<slice>_train``, ``<slice>_held_out``; the bridge also has ``bridge_new``)."""
    return json.load(open(Path(root) / "split.json"))


def spectra_dir(path: str | Path | None = None) -> Path:
    """Directory of the spectrum pickles: ``path``, else ``$FEII_SPECTRA``, else ``./spectra``."""
    return Path(path or os.environ.get("FEII_SPECTRA", "spectra"))


def slice_linelist(name: str, root: str | Path = "training") -> str:
    """Line list for a slice: the shipped list for the bridge, else the wide list cut to the slice grid (cached)."""
    sl = SLICES[name]
    if sl.rest_range is None:
        return "pruned"
    path = Path(root) / "linelists" / f"linelist_{name}.npz"
    if not path.exists():
        lo, hi = sl.rest_range
        gmin, gmax = lo - 150.0, hi + 250.0
        d = dict(np.load(data_path("linelist_wide.npz")))
        # Lines must sit inside the rendering grid: JAX scatter wraps negative indices around.
        k = (d["wave"] > gmin + 30.0) & (d["wave"] < gmax - 30.0)
        out = {key: (v[k] if np.ndim(v) and len(v) == len(d["wave"]) else v) for key, v in d.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    return str(path)


def slice_settings(name: str, *, tie: float | None = 0.75, root: str | Path = "training", mode: str = "learn") -> FitSettings:
    """Fit settings of one slice: rest range, metal fit range and grid, line list, windows and width tie."""
    sl = SLICES[name]
    base = FitSettings()
    feii = dataclasses.replace(base.feii, width_tie_ratio=tie, line_list=slice_linelist(name, root))
    extra = {}
    if sl.rest_range is not None:
        lo, hi = sl.rest_range
        feii = dataclasses.replace(feii, fit_range=(lo + 50.0, hi - 50.0), grid_min=lo - 150.0, grid_max=hi + 250.0,
                                   window_lines=tuple(feii.window_lines) + tuple(sl.extra_windows))
        extra["rest_range"] = (lo, hi)
    return dataclasses.replace(base, feii=feii, mode=mode, **extra)


def _window_flux(wave, flux, center, kms=5000.0):
    k = np.abs(wave - center) < center * kms / C_KMS
    return float(np.trapezoid(flux[k], wave[k])) if k.sum() > 1 else float("nan")


def _summary_row(o, r, names):
    lp = r.line_params
    f_hb = float(np.exp(np.asarray(lp["log_f_hb"], float)).sum())
    other = [n for n in names if n not in ("Hb", "Hg")]
    f_hd = float(np.exp(np.asarray(lp["log_f_other"], float))[other.index("Hd")].sum()) if "Hd" in other else np.nan
    fe = r.parts["fe"] * (1 + r.z)
    return dict(
        object=o, z=r.z, chi2_n=r.chi2 / r.n, n=r.n,
        metal_fwhm=r.logs["width"]["metal_fwhm_kms"], hbeta_fwhm=r.logs["width"]["hbeta_fwhm_kms"],
        hg_hb=float(np.exp(float(np.ravel(lp["log_hg_hb"])[0]))), hd_hb=f_hd / f_hb,
        metal_in_hg=_window_flux(r.wave_rest, fe, 4341.68), metal_in_hd=_window_flux(r.wave_rest, fe, 4102.89),
        pass1_chi2_n=(r.pass1["chi2"] / r.pass1["n"]) if r.pass1 else float("nan"),
    )


def run_learning(name: str, *, root: str | Path = "training", spectra: str | Path | None = None,
                 which: Sequence[str] = ("train", "held_out"), tie: float | None = 0.75, chunk: int = 8,
                 label: str = "learn") -> Path:
    """Learning-mode fits of one slice's objects; resumable (existing fits are skipped).

    Writes ``<root>/<label>_<slice>/fit_<object>.pkl`` and appends one JSON line per object
    to ``summary.jsonl`` there (chi2/N, metal and H-beta widths, H-gamma and H-delta
    ratios, chi2/N of the composite-template pass). A chunk that fails is reported and
    skipped, so a long run continues.
    """
    import jax

    from .fitting import fit_spectra
    from .lines import make_broad_line_component
    from .spectra import load_spectrum

    split = load_split(root)
    objects = [o for w in which for o in split.get(f"{name}_{w}", [])]
    out = Path(root) / f"{label}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    settings = slice_settings(name, tie=tie, root=root)
    names = list(make_broad_line_component(settings.lines).metadata["line_names"])
    todo = [o for o in objects if not (out / f"fit_{o}.pkl").exists()]
    src = spectra_dir(spectra)
    print(f"{time.strftime('%I:%M %p')} {name}: {len(objects)} objects, {len(todo)} to fit -> {out}", flush=True)
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        t0 = time.time()
        try:
            specs = [load_spectrum(src / f"{o}.pkl", settings) for o in part]
            results = fit_spectra(specs, settings, feii_inits=["reference"] * len(specs), verbose=False)
            with open(out / "summary.jsonl", "a") as fh:
                for o, r in zip(part, results):
                    r.save(out / f"fit_{o}.pkl")
                    fh.write(json.dumps(_summary_row(o, r, names)) + "\n")
            print(f"{time.strftime('%I:%M %p')} chunk {start // chunk + 1}: {len(part)} fits in {time.time() - t0:.0f} s; "
                  f"chi2/N {', '.join(f'{r.chi2 / r.n:.2f}' for r in results)}", flush=True)
        except Exception:  # keep going with the next chunk
            print(f"{time.strftime('%I:%M %p')} chunk {start // chunk + 1} FAILED ({', '.join(part)}):", flush=True)
            traceback.print_exc()
        jax.clear_caches()
    return out


def training_fits(root: str | Path = "training", *, label: str = "learn", chi2_max: float = CHI2_MAX) -> list[str]:
    """Training (never held-out) learning fits of every slice with chi2/N at most ``chi2_max``."""
    split = load_split(root)
    chi2 = {}
    for summary in Path(root).glob(f"{label}_*/summary.jsonl"):
        for line in open(summary):
            r = json.loads(line)
            chi2[r["object"]] = r["chi2_n"]
    files = []
    for name in SLICES:
        for key in (f"{name}_train",) + (("bridge_new",) if name == "bridge" else ()):
            for o in split.get(key, []):
                f = Path(root) / f"{label}_{name}" / f"fit_{o}.pkl"
                if f.exists() and chi2.get(o, 0.0) <= chi2_max:
                    files.append(str(f))
    return files


# Strong emission lines (rest Å, vacuum) excluded from the basis fit: within ``line_mask_kms`` of
# these, the learning fits' metal model can absorb line flux, and the components would carry it.
STRONG_LINES_REST = {
    "Lya": 1215.67, "NV": 1240.14, "SiIV": 1396.75, "OIV]": 1402.06, "CIV": 1549.06, "HeII1640": 1640.42,
    "AlIII": 1857.40, "SiIII]": 1892.03, "CIII]": 1908.73, "MgII": 2798.75, "Hg": 4341.68, "Hb": 4862.68,
    "[OIII]": 5008.24, "Ha": 6564.61, "OI8446": 8446.36, "CaT8498": 8500.36, "CaT8542": 8544.44, "CaT8662": 8664.52,
}


def strong_line_mask(grid, kms: float = 3000.0) -> np.ndarray:
    """True on grid pixels within ``kms`` of a strong emission line (:data:`STRONG_LINES_REST`)."""
    grid = np.asarray(grid, dtype=float)
    near = np.zeros(grid.shape, dtype=bool)
    for lam in STRONG_LINES_REST.values():
        near |= np.abs(grid / lam - 1.0) < kms / C_KMS
    return near


def _bridge_masked(h, masked):
    """Replace ``h`` on each contiguous masked run by a straight line between the run's neighbors."""
    h = np.array(h, dtype=float)
    idx = np.flatnonzero(masked)
    if idx.size == 0:
        return h
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    n = h.size
    for run in runs:
        lo, hi = run[0] - 1, run[-1] + 1
        left = h[lo] if lo >= 0 else (h[hi] if hi < n else 0.0)
        right = h[hi] if hi < n else left
        h[run] = np.linspace(left, right, run.size + 2)[1:-1]
    return h


def basis_report(path: str | Path) -> str:
    """Per-component summary of a basis file: flux range, peak and nearest strong line, band means."""
    d = np.load(path, allow_pickle=True)
    g, b = np.asarray(d["wave"], float), np.asarray(d["basis"], float)
    dl = np.gradient(g)
    total = b.sum(0)
    bands = ((1200, 2000), (2200, 3000), (4434, 4684), (6000, 8800))
    lines = [f"{Path(path).name}: K={b.shape[0]}, learned range {float(d['learned_range'][0]):.0f}-"
             f"{float(d['learned_range'][1]):.0f} A | summed basis mean "
             + " | ".join(f"{lo}-{hi} {np.mean(total[(g > lo) & (g < hi)]):.3g}" for lo, hi in bands)]
    names = np.array(list(STRONG_LINES_REST)); waves = np.array(list(STRONG_LINES_REST.values()))
    for i, row in enumerate(b):
        c = np.cumsum(row * dl); c /= max(c[-1], 1e-300)
        lo, hi = g[np.searchsorted(c, 0.05)], g[min(np.searchsorted(c, 0.95), g.size - 1)]
        pk = g[np.argmax(row)]
        near = names[np.argmin(np.abs(waves - pk))]
        band = np.mean(row[(g > 4434) & (g < 4684)])
        lines.append(f"  comp {i + 1}: 5-95% flux {lo:.0f}-{hi:.0f} A, peak {row.max():.3g} at {pk:.0f} A "
                     f"(nearest strong line {near}), peak / band mean {row.max() / max(band, 1e-300):.3g}")
    return "\n".join(lines)


def build_spectral_basis(fit_files: Sequence[str], k: int, out: str | Path, *, species: Iterable[str] = METAL_SPECIES,
                         fwhm: float = 900.0, dv: float = 25.0, iters: int = 3000, restarts: int = 3,
                         seed: int = 2, line_mask_kms: float = 0.0, min_coverage: int = 20) -> dict:
    """Masked NMF of the fits' rendered metal spectra into K basis spectra for jaxsedfit.

    Each fit's line intensities (window rules applied) of ``species`` are rendered at FWHM
    ``fwhm`` on a log-wavelength grid over 1150-9300 Å, masked outside its rest coverage
    (less 3000 km/s per end) and normalized by its Fe II flux in 2250-5100 Å. NMF
    (V ~ W H, weights = coverage masks) gives K spectra. With ``line_mask_kms`` > 0 (off by
    default), pixels that close to a strong emission line (:data:`STRONG_LINES_REST`) are left
    out of the fit and bridged linearly; with ``predict_in_windows`` learning fits the metal
    emission under the lines is already a prediction, so no mask is needed. No template enters: outside the
    learned range the basis is zero, reached by a 100 Å cosine taper inside each edge. Every
    component is scaled to its typical amplitude among the objects that use it, so all mean
    weights are 1, and the summed
    basis follows jaxsedfit's Fe II amplitude convention (mean FEII_OPTICAL_BAND_MEAN over
    FEII_OPTICAL_BAND_A).
    Writes ``out`` (keys ``wave``, ``basis``, ``mean_weights``, ``component_names``,
    ``learned_range``, ``provenance``) and returns a short summary.
    """
    from jaxsedfit.preload import FEII_OPTICAL_BAND_A, FEII_OPTICAL_BAND_MEAN

    from . import nmf

    X, _, wave, _, cov, objs = nmf.load_intensities_masked(fit_files, species=tuple(species))
    keep = X.max(0) > 1e-6 * X.max()
    X, kw = X[:, keep], wave[keep]
    R, grid = nmf.render_operator(kw, fwhm, dv=dv, lo=1150.0, hi=9300.0)
    V = np.asarray((R.T @ X.T).T) / (grid * (dv / C_KMS))  # line flux per pixel -> flux density
    M = np.array([(grid > lo) & (grid < hi) for lo, hi in cov], dtype=float)
    line_masked = strong_line_mask(grid, line_mask_kms) if line_mask_kms else np.zeros(grid.size, dtype=bool)
    M = M * ~line_masked  # strong-line windows never shape the components
    # Only pixels observed by at least min_coverage training fits are learned: where few objects cover a
    # pixel, nothing anchors a component's amplitude and NMF can inflate it by orders of magnitude.
    n_cov = M.sum(0)
    well = n_cov >= min_coverage
    M = M * well
    MV = M * V
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        W = rng.random((V.shape[0], k)) + 0.1
        H = rng.random((k, V.shape[1])) * (MV.sum(0) / np.maximum(M.sum(0), 1))[None, :] + 1e-12
        for _ in range(iters):
            W *= (MV @ H.T) / ((M * (W @ H)) @ H.T + 1e-30)
            H *= (W.T @ MV) / (W.T @ (M * (W @ H)) + 1e-30)
        err = float(np.linalg.norm(M * (V - W @ H)) / np.linalg.norm(MV))
        if best is None or err < best[0]:
            best = (err, W.copy(), H.copy())
    err, W, H = best
    span = np.flatnonzero(well)
    if span.size == 0:
        raise ValueError(f"no pixel is covered by {min_coverage} training fits")
    lr = (float(grid[span[0]]), float(grid[span[-1]]))
    # No template enters the basis: zero outside the learned range, 100 A cosine taper inside each edge.
    taper = np.clip(np.minimum(grid - lr[0], lr[1] - grid) / 100.0, 0.0, 1.0)
    # Under the strong lines the basis is bridged linearly from the window edges (smooth Fe II there).
    H = np.array([_bridge_masked(h, line_masked) for h in H])
    H = H * (0.5 - 0.5 * np.cos(np.pi * taper))
    scale_h = np.maximum(H.sum(1, keepdims=True), 1e-300)
    H, W = H / scale_h, W * scale_h.T
    # Reference shape from the data: amplitudes such that the summed basis matches the median metal spectrum
    # of the training fits (per pixel, over the fits that observe it), fitted by non-negative least squares
    # on the learned range. A component the fit drops keeps 5% of the mean amplitude so it stays usable.
    from scipy.optimize import nnls

    target = np.array([np.median(V[M[:, j] > 0, j]) if M[:, j].any() else 0.0 for j in range(V.shape[1])])
    fit_px = np.flatnonzero(M.sum(0) > 0)[::4]
    amp, _ = nnls(H[:, fit_px].T, target[fit_px])
    amp = np.maximum(amp, 0.05 * max(float(amp.mean()), 1e-300))
    basis = H * amp[:, None]
    mean_weights = np.ones(basis.shape[0])
    band = (grid > FEII_OPTICAL_BAND_A[0]) & (grid < FEII_OPTICAL_BAND_A[1])
    basis *= FEII_OPTICAL_BAND_MEAN / np.mean(basis.sum(0)[band])
    names = np.array([f"nmf_spectral_{i + 1}" for i in range(k)])
    prov = (f"feii_template spectral-space masked NMF (K={k}, {len(objs)} fits, relative error {err:.3f}); "
            f"{' + '.join(species)} (all called Fe II in jaxsedfit) rendered at FWHM {fwhm:.0f} km/s; learned range "
            f"{lr[0]:.0f}-{lr[1]:.0f} A, zero outside it (no template); built {time.strftime('%Y-%m-%d %I:%M %p')}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, wave=grid, basis=basis, mean_weights=mean_weights, component_names=names,
                        learned_range=np.array(lr), provenance=np.array(prov), W=W, objs=np.array(objs))
    return {"k": k, "n_fits": len(objs), "relative_error": err, "learned_range": lr, "out": str(out)}


# ---- jaxsedfit fits with the composite and with a basis (K selection) -----------------------------

_WINDOWS_CHI2 = {"uv_2200_3500": (2200, 3500), "edge_3550_3950": (3550, 3950), "opt_4400_5500": (4400, 5500)}


def fit_jaxsedfit(spectrum_pkl: str | Path, name: str, out_dir: str | Path, *, basis: str | Path | None = None,
                  sdss: bool = False, ssp_file: str | None = None, instrument: str | None = None,
                  aperture_arcsec: float | None = None, resolving_power: float | None = None,
                  plot_pdf: str | Path | None = None, polynomial_tilt: bool = False) -> dict:
    """Fit one spectrum in plain jaxsedfit (spectrum only, MAP) with the composite (``basis=None``) or a basis.

    Needs a jaxsedfit with the Fe II basis option. The setup is jaxsedfit's demo setup:
    power law, host, tied lines, Fe II and Balmer continuum, 4000 MAP steps; DESI (1.5"
    fiber, R = 4000) or SDSS (3", R = 2000); ``instrument``, ``aperture_arcsec`` and
    ``resolving_power`` override these (for example BOSS: 2", R = 2000). With
    ``plot_pdf`` jaxsedfit's standard spectrum figure (``plot_spectrum``) is saved there.
    ``polynomial_tilt`` adds jaxsedfit's multiplicative flux-calibration polynomial (one
    curvature term at the default order 2; off by default, as in jaxsedfit). Writes ``fit_<name>_<composite|basis>.npz``,
    appends a summary row (chi2/N overall and in the UV Fe II, Balmer-edge and optical Fe II
    windows) to ``summary.jsonl`` in ``out_dir`` and returns the row.
    """
    from jaxsedfit import (
        AGNConfig, FitConfig, GalaxyConfig, InferenceConfig, JAXSEDFit, Observation, OutputConfig, SpectroscopyData,
        SpectrumConfig,
    )
    from jaxsedfit.config import FeIITemplate

    label = "composite" if basis is None else "basis"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = pickle.load(open(spectrum_pkl, "rb"))
    wave, ivar = np.asarray(d["wave"], float), np.asarray(d["ivar"], float)
    good = np.isfinite(d["flux"]) & (ivar > 0)
    wave, flux, ivar = wave[good], np.asarray(d["flux"], float)[good], ivar[good]
    to_mjy = 1.0e-17 * wave**2 / 2.99792458e18 / 1.0e-26
    z = float(d["z"])
    agn = dict(agn_type=1, line_flux_scale_mjy=float(np.nanmedian(flux * to_mjy)))
    if basis is not None:
        B = np.load(basis)
        agn["feii_template"] = FeIITemplate(name="desi_nmf_training", wave=B["wave"], basis=B["basis"],
                                            mean_weights=B["mean_weights"], wavelength_unit="angstrom")
    cfg = FitConfig(
        observation=Observation(object_id=name, redshift=z),
        spectroscopy=SpectroscopyData(
            wave_obs=wave, fluxes=flux * to_mjy, errors=to_mjy / np.sqrt(ivar),
            instrument=instrument or ("SDSS" if sdss else "DESI"),
            aperture_diameter_arcsec=aperture_arcsec or (3.0 if sdss else 1.5),
            resolving_power=resolving_power or (2000.0 if sdss else 4000.0)),
        galaxy=GalaxyConfig(dsps_ssp_fn=ssp_file or os.environ.get("DSPS_SSP_FN", "tempdata.h5"), n_wave=512),
        agn=AGNConfig(**agn),
        spectrum=SpectrumConfig(power_law_enabled=True, host_enabled=True, lines_enabled=True, tied_lines=True,
                                feii_enabled=True, balmer_continuum_enabled=True,
                                polynomial_tilt_enabled=True if polynomial_tilt else None),
        inference=InferenceConfig(method="map", map_steps=4000, learning_rate=5e-3, seed=3),
        output=OutputConfig(plot_fig=False, save_fig=False, save_result=False),
    )
    t0 = time.time()
    fitter = JAXSEDFit(cfg)
    result = fitter.fit(progress_bar=False)
    spec = result.predict().spectrum
    if plot_pdf is not None:  # jaxsedfit's standard spectrum figure
        import matplotlib

        matplotlib.use("pdf")
        fig = fitter.plot_spectrum(show_plot=False)
        fig.savefig(plot_pdf)
        matplotlib.pyplot.close(fig)

    def first(x):
        x = np.asarray(x, float)
        return x[0] if x.ndim > 1 else x

    obs, err = np.asarray(fitter.context.spec_fluxes, float), np.asarray(fitter.context.spec_errors, float)
    mask = np.asarray(fitter.context.spec_mask, bool)
    model = first(spec.model_flux_mjy)
    rest = np.asarray(spec.wavelength_obs_angstrom, float) / (1 + z)
    r2 = ((obs - model) / err) ** 2
    row = dict(name=name, label=label, z=z, seconds=time.time() - t0, chi2_n=float(np.mean(r2[mask])), n=int(mask.sum()))
    for key, (lo, hi) in _WINDOWS_CHI2.items():
        k = mask & (rest > lo) & (rest < hi)
        row[key] = float(np.mean(r2[k])) if k.sum() > 50 else float("nan")
    np.savez(out_dir / f"fit_{name}_{label}.npz", wave_rest=rest, flux_mjy=obs, err_mjy=err, mask=mask, model=model,
             continuum=first(spec.continuum_flux_mjy), lines=first(spec.line_flux_density_mjy),
             feii=first(spec.feii_flux_density_mjy), balmer=first(spec.balmer_flux_density_mjy),
             host=first(spec.observations[0].host_flux_mjy), disk=first(spec.observations[0].disk_flux_mjy), z=z)
    with open(out_dir / "summary.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def kselect_objects(root: str | Path = "training", spectra: str | Path | None = None, n_bridge: int = 6,
                    exclude: Iterable[str] = ()) -> list[tuple[str, Path]]:
    """Held-out objects for the K selection: ``n_bridge`` bridge objects evenly spaced through the bridge
    held-out list, then every other slice's held-out objects, without ``split["known_bal"]`` and ``exclude``."""
    split, src = load_split(root), spectra_dir(spectra)
    held = split.get("bridge_held_out", [])
    pick = [held[i] for i in np.linspace(0, len(held) - 1, min(n_bridge, len(held))).round().astype(int)] if held else []
    for name in SLICES:
        if name != "bridge":
            pick += split.get(f"{name}_held_out", [])
    exclude = set(exclude) | set(split.get("known_bal", []))
    return [(o, src / f"{o}.pkl") for o in dict.fromkeys(pick) if o not in exclude and (src / f"{o}.pkl").exists()]


def kselect(ks: Sequence[int] = (3, 4, 6), *, root: str | Path = "training", spectra: str | Path | None = None,
            out: str | Path = "validation/kselect", extra: Sequence[tuple[str, str, bool]] = (),
            exclude: Iterable[str] = ()) -> None:
    """Fit the held-out objects with the composite (once) and with each basis ``<root>/basis/feii_basis_K<K>.npz``.

    ``extra`` adds (name, spectrum pickle, is_sdss) entries. Fits that exist are skipped.
    Writes ``<out>/fit_*.npz``, ``<out>/summary.jsonl`` (label ``composite`` or ``K<K>``)
    and a table ``<out>/summary_table.txt``.
    """
    out = Path(out)
    objs = [(n, Path(p), False) for n, p in kselect_objects(root, spectra, exclude=exclude)] + \
           [(n, Path(p), s) for n, p, s in extra]
    for name, pkl, sdss in objs:
        if not (out / f"fit_{name}_composite.npz").exists():
            fit_jaxsedfit(pkl, name, out, sdss=sdss)
        for K in ks:
            sub = out / f"K{K}"
            if not (sub / f"fit_{name}_basis.npz").exists():
                fit_jaxsedfit(pkl, name, sub, basis=Path(root) / "basis" / f"feii_basis_K{K}.npz", sdss=sdss)
    write_kselect_table(out, ks)
    plot_kselect(out, ks)


def plot_kselect(out: str | Path, ks: Sequence[int]) -> None:
    """One comparison figure per object and K: ``<out>/K<K>/figures/<object>.pdf``."""
    from .plotting import plot_basis_comparison

    out = Path(out)
    comp = {r["name"]: r for r in map(json.loads, open(out / "summary.jsonl"))} if (out / "summary.jsonl").exists() else {}
    for K in ks:
        sub = out / f"K{K}"
        if not (sub / "summary.jsonl").exists():
            continue
        (sub / "figures").mkdir(exist_ok=True)
        for r in map(json.loads, open(sub / "summary.jsonl")):
            n = r["name"]
            if n in comp and (out / f"fit_{n}_composite.npz").exists():
                plot_basis_comparison(out / f"fit_{n}_composite.npz", sub / f"fit_{n}_basis.npz", sub / "figures" / f"{n}.pdf",
                                      title=f"{n}, z = {r['z']:.3f}", basis_label=f"K = {K} basis",
                                      chi2=(comp[n]["chi2_n"], r["chi2_n"]))


def write_kselect_table(out: str | Path, ks: Sequence[int]) -> str:
    """Table of chi2/N per object: composite and each K (overall and per window)."""
    out = Path(out)
    rows = {}
    for f, lab in [(out / "summary.jsonl", "composite")] + [(out / f"K{K}" / "summary.jsonl", f"K{K}") for K in ks]:
        if f.exists():
            for r in map(json.loads, open(f)):
                rows[(r["name"], lab)] = r
    labels = ["composite"] + [f"K{K}" for K in ks]
    lines = ["object | " + " | ".join(f"{w}: {' / '.join(labels)}" for w in ("chi2_n",) + tuple(_WINDOWS_CHI2))]
    for name in sorted({n for n, _ in rows}):
        cells = []
        for w in ("chi2_n",) + tuple(_WINDOWS_CHI2):
            vals = [rows.get((name, lab), {}).get(w, float("nan")) for lab in labels]
            cells.append(" / ".join("-" if not np.isfinite(v) else f"{v:.2f}" for v in vals))
        lines.append(f"{name} | " + " | ".join(cells))
    text = "\n".join(lines) + "\n"
    (out / "summary_table.txt").write_text(text)
    return text
