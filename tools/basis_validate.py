"""Fit spectra in plain jaxsedfit with the composite Fe II template and with a K-component basis.

Usage: python tools/basis_validate.py --basis training/basis_prelim/feii_desi_nmf_K3.npz --out validation/jaxsedfit_basis
       <name>=<spectrum.pkl>[:sdss] ...

Each spectrum is fitted twice (spectrum only, MAP, the jaxsedfit PR #183 demo setup):
once with the default composite and once with the basis (inline FeIITemplate). The
spectrum pickle holds wave (observed A), flux and ivar (1e-17 cgs) and z; ``:sdss``
selects the SDSS setup (3" fiber, R = 2000) instead of DESI (1.5", R = 4000). Writes
fit_<name>_<composite|basis>.npz with the model components and a summary.jsonl.
Needs jaxsedfit with the Fe II basis (branch agent/feii-basis) on PYTHONPATH.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from jaxsedfit import (
    AGNConfig, FitConfig, GalaxyConfig, InferenceConfig, JAXSEDFit, Observation, OutputConfig, SpectroscopyData,
    SpectrumConfig,
)
from jaxsedfit.config import FeIITemplate

ap = argparse.ArgumentParser()
ap.add_argument("spectra", nargs="+")
ap.add_argument("--basis", required=True)
ap.add_argument("--out", default="validation/jaxsedfit_basis")
ap.add_argument("--reuse-composite", default=None, help="directory whose composite fits (npz + summary rows) are copied in")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
if args.reuse_composite:
    import shutil

    src = Path(args.reuse_composite)
    have = {(r["name"], r["label"]) for r in map(json.loads, open(out / "summary.jsonl"))} if (out / "summary.jsonl").exists() else set()
    for f in src.glob("fit_*_composite.npz"):
        if not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    if (src / "summary.jsonl").exists():
        with open(out / "summary.jsonl", "a") as fh:
            for r in map(json.loads, open(src / "summary.jsonl")):
                if r["label"] == "composite" and (r["name"], "composite") not in have:
                    fh.write(json.dumps(r) + "\n")
B = np.load(args.basis)
basis_template = FeIITemplate(name="desi_nmf_prelim", wave=B["wave"], basis=B["basis"], mean_weights=B["mean_weights"],
                              wavelength_unit="angstrom")
WINDOWS = {"uv_2200_3500": (2200, 3500), "edge_3550_3950": (3550, 3950), "opt_4400_5500": (4400, 5500)}


def first(x):
    x = np.asarray(x, float)
    return x[0] if x.ndim > 1 else x


for item in args.spectra:
    name, path = item.split("=", 1)
    sdss = path.endswith(":sdss")
    path = path.removesuffix(":sdss")
    d = pickle.load(open(path, "rb"))
    wave, ivar = np.asarray(d["wave"], float), np.asarray(d["ivar"], float)
    good = np.isfinite(d["flux"]) & (ivar > 0)
    wave, flux, ivar = wave[good], np.asarray(d["flux"], float)[good], ivar[good]
    to_mjy = 1.0e-17 * wave**2 / 2.99792458e18 / 1.0e-26
    z = float(d["z"])
    for label, template in (("composite", None), ("basis", basis_template)):
        f_out = out / f"fit_{name}_{label}.npz"
        if f_out.exists():
            continue
        agn_kwargs = dict(agn_type=1, line_flux_scale_mjy=float(np.nanmedian(flux * to_mjy)))
        if template is not None:
            agn_kwargs["feii_template"] = template
        cfg = FitConfig(
            observation=Observation(object_id=name, redshift=z),
            spectroscopy=SpectroscopyData(
                wave_obs=wave, fluxes=flux * to_mjy, errors=to_mjy / np.sqrt(ivar), instrument="SDSS" if sdss else "DESI",
                aperture_diameter_arcsec=3.0 if sdss else 1.5, resolving_power=2000.0 if sdss else 4000.0,
            ),
            galaxy=GalaxyConfig(dsps_ssp_fn="/Users/colinburke/research/jaxqsofit/tempdata.h5", n_wave=512),
            agn=AGNConfig(**agn_kwargs),
            spectrum=SpectrumConfig(power_law_enabled=True, host_enabled=True, lines_enabled=True, tied_lines=True,
                                    feii_enabled=True, balmer_continuum_enabled=True),
            inference=InferenceConfig(method="map", map_steps=4000, learning_rate=5e-3, seed=3),
            output=OutputConfig(plot_fig=False, save_fig=False, save_result=False),
        )
        t0 = time.time()
        fitter = JAXSEDFit(cfg)
        result = fitter.fit(progress_bar=False)
        pred = result.predict()
        spec = pred.spectrum
        obs = np.asarray(fitter.context.spec_fluxes, float)
        err = np.asarray(fitter.context.spec_errors, float)
        mask = np.asarray(fitter.context.spec_mask, bool)
        model = first(spec.model_flux_mjy)
        rest = np.asarray(spec.wavelength_obs_angstrom, float) / (1 + z)
        r2 = ((obs - model) / err) ** 2
        row = dict(name=name, label=label, z=z, seconds=time.time() - t0, chi2_n=float(np.mean(r2[mask])), n=int(mask.sum()))
        for key, (lo, hi) in WINDOWS.items():
            k = mask & (rest > lo) & (rest < hi)
            row[key] = float(np.mean(r2[k])) if k.sum() > 50 else float("nan")
        if "spectral_feii_basis_weights" in pred.keys():
            row["basis_weights"] = np.round(first(pred["spectral_feii_basis_weights"]), 4).tolist()
        np.savez(f_out, wave_rest=rest, flux_mjy=obs, err_mjy=err, mask=mask, model=model,
                 continuum=first(spec.continuum_flux_mjy), lines=first(spec.line_flux_density_mjy),
                 feii=first(spec.feii_flux_density_mjy), balmer=first(spec.balmer_flux_density_mjy),
                 host=first(spec.observations[0].host_flux_mjy), disk=first(spec.observations[0].disk_flux_mjy), z=z)
        with open(out / "summary.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
