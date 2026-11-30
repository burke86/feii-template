"""Pure-JAX metal line model: line strengths, window rule, caps, and rendering.

Line strengths (learning mode)::

    I = A_species x P(upper term) x E(lower term) x gf / lambda^3 x exp(theta_multiplet)

with theta only for Fe II. ``P`` and ``E`` are exp(th_up) and exp(th_lo). Terms and
multiplets that are not free (see ``fast_params``) take the mean of the free values
of their species. Inside the windows around the strong broad lines, Ti II, Cr II
and Fe III lines use the species-mean term strengths and Fe II lines lose the
multiplet deviation (under Mg II, Fe II also uses species-mean terms). Ti II and
Cr II are capped relative to Fe II in amplitude and in rendered flux.

In template mode the intensities are ``sum_k exp(a_k) H_k`` for a fixed basis ``H``
(one row per component, one column per line).

Rendering deposits the intensities onto a log-wavelength grid (linear split between
neighbouring cells), divides by the cell width in Å to get a flux density, and
broadens with a Gaussian by FFT. Fe III has its own width and shift in learning
mode; template mode uses one width and shift for all lines.

All functions take a ``metadata`` mapping built by :func:`build_metadata`, so the
same code runs inside jaxsedfit (as a custom component evaluator) and on its own.
Intensities are integrated line fluxes in units of 1e-17 erg s^-1 cm^-2 (rest
frame scaled by 1 + z, see :mod:`feii_template.component`), and rendered spectra
are flux densities per Å.
"""
from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from .config import C_KMS, MGII_WAVE, FeIIModelConfig
from .linelist import LineList

MINOR_SPECIES = ("TiII", "CrII", "NiII")


def make_grid(cfg: FeIIModelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Log-wavelength rendering grid and the FFT velocity axis (km/s)."""
    grid = np.exp(np.arange(np.log(cfg.grid_min), np.log(cfg.grid_max), cfg.dv_kms / C_KMS))
    nfft = 1 << int(np.ceil(np.log2(len(grid) + 2000)))
    vk = np.fft.fftfreq(nfft) * nfft * cfg.dv_kms
    return grid, vk


def broaden(spec_grid, fwhm, vk, n_grid: int):
    """Convolve a gridded spectrum with a Gaussian of FWHM ``fwhm`` (km/s) by FFT."""
    nfft = vk.shape[0]
    ker = jnp.exp(-0.5 * (vk / (fwhm / 2.3548)) ** 2)
    ker = ker / ker.sum()
    return jnp.fft.irfft(jnp.fft.rfft(spec_grid, nfft) * jnp.fft.rfft(ker), nfft)[:n_grid]


def deposit(line_wave, inten, v, grid, dv_kms: float):
    """Deposit line intensities (shifted by ``v`` km/s) onto the grid as a flux density."""
    x = jnp.log(line_wave * (1 + v / C_KMS) / grid[0]) / (dv_kms / C_KMS)
    i0 = jnp.floor(x).astype(int)
    fr = x - i0
    g = jnp.zeros(grid.shape[0]).at[i0].add(inten * (1 - fr)).at[i0 + 1].add(inten * fr)
    return g / (grid * (dv_kms / C_KMS))


def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def build_metadata(ll: LineList, cfg: FeIIModelConfig, masks: Mapping[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Collect the static arrays of the learning-mode model for a line list.

    ``masks`` (``m_mult``, ``m_up``, ``m_lo``; 1 = free) select the free multiplet
    deviations and term strengths. By default every Fe II multiplet and every term is
    free.
    """
    grid, vk = make_grid(cfg)
    lw = ll.wave
    sn = list(ll.species_names)
    base0 = 10 ** ll.loggf / (lw / 4500.0) ** 3
    norm_s = np.bincount(ll.species_index, base0, minlength=len(sn))
    centers = list(cfg.window_lines)
    wide = [float(c) for c in getattr(cfg, "wide_window_lines", ())]
    kms = [getattr(cfg, "wide_window_kms", cfg.window_kms) if any(abs(c - x) < 0.5 for x in wide) else cfg.window_kms
           for c in centers]
    in_win = np.any([np.abs(lw - c) < c * k / C_KMS for c, k in zip(centers, kms)], axis=0).astype(float)
    in_mg = (np.abs(lw - MGII_WAVE) < MGII_WAVE * cfg.window_kms / C_KMS).astype(float)
    is_fe = ll.is_fe.astype(float)
    fe_windows = in_win if getattr(cfg, "fe_window_all", False) else (in_mg if cfg.fe_window_mgii else 0.0 * in_mg)
    pred = in_win * (1.0 - is_fe) + fe_windows * is_fe
    keep_theta = 1.0 - in_win
    if cfg.predict_in_windows and cfg.window_terms == "species_mean":
        # Every window line, of every species, takes its species' mean terms and no multiplet deviation: the
        # prediction uses only what the whole term population outside the windows says, never single terms
        # set by a few window-edge lines.
        pred = in_win
    elif cfg.predict_in_windows:
        if cfg.window_terms not in ("own", "hybrid"):
            raise ValueError(f"window_terms must be 'species_mean', 'own' or 'hybrid', not {cfg.window_terms!r}")
        # "own": every window line keeps its own terms and multiplet deviation. "hybrid": only where the lines
        # outside the windows constrain them (window_own_term_min_frac); otherwise the species mean.
        in_range = (lw > cfg.fit_range[0]) & (lw < cfg.fit_range[1])
        wgt = base0 / norm_s[ll.species_index] * in_range

        def frac_out(idx, n):
            tot = np.bincount(idx, wgt, minlength=n)
            return np.bincount(idx, wgt * (1.0 - in_win), minlength=n) / np.maximum(tot, 1e-300)

        t = 0.0 if cfg.window_terms == "own" else float(cfg.window_own_term_min_frac)
        own = ((frac_out(ll.up_index, len(ll.up_names))[ll.up_index] >= t)
               & (frac_out(ll.lo_index, len(ll.lo_names))[ll.lo_index] >= t)).astype(float)
        pred = in_win * (1.0 - own)
        keep_theta = 1.0 - in_win * (frac_out(ll.mult_index, len(ll.mult_names))[ll.mult_index] < t)
    if masks is None:
        m_mult = np.ones(len(ll.mult_names))
        m_up = np.ones(len(ll.up_names))
        m_lo = np.ones(len(ll.lo_names))
    else:
        m_mult, m_up, m_lo = (np.asarray(masks[k], float) for k in ("m_mult", "m_up", "m_lo"))
    m_mult = m_mult.copy()
    if "other" in ll.mult_names:
        m_mult[list(ll.mult_names).index("other")] = 0.0
    lo_fit, hi_fit = cfg.fit_range
    minor_s = np.array([1.0 if s in MINOR_SPECIES else 0.0 for s in sn])
    sig_up = np.array([cfg.term_sigma_minor if u.split(":")[0] in MINOR_SPECIES else cfg.term_sigma for u in ll.up_names])
    sig_lo = np.array([cfg.term_sigma_minor if u.split(":")[0] in MINOR_SPECIES else cfg.term_sigma for u in ll.lo_names])
    return {
        "grid": grid, "vk": vk, "dv_kms": float(cfg.dv_kms),
        "line_wave": lw, "base0": base0, "norm_s": norm_s,
        "sidx": ll.species_index.astype(np.int32), "uidx": ll.up_index.astype(np.int32),
        "lidx": ll.lo_index.astype(np.int32), "midx": ll.mult_index.astype(np.int32),
        "up_sp": ll.up_species.astype(np.int32), "lo_sp": ll.lo_species.astype(np.int32),
        "is_fe": is_fe, "is_fe3": (ll.species == "FeIII").astype(float),
        "is_ti": (ll.species == "TiII").astype(float), "is_cr": (ll.species == "CrII").astype(float),
        "is_ni": (ll.species == "NiII").astype(float),
        "minor_species": minor_s, "in_window": in_win, "window_pred": pred, "keep_theta": keep_theta,
        "predict_in_windows": bool(cfg.predict_in_windows),
        "term_bound": None if getattr(cfg, "term_bound", None) is None else float(cfg.term_bound),
        "in_fit_range": ((lw > lo_fit) & (lw < hi_fit)).astype(float),
        "m_mult": m_mult, "m_up": m_up, "m_lo": m_lo, "sig_up": sig_up, "sig_lo": sig_lo,
        "species_names": tuple(sn), "n_species": len(sn), "i_fe": sn.index("FeII"),
        "i_cr": sn.index("CrII") if "CrII" in sn else -1, "i_ti": sn.index("TiII") if "TiII" in sn else -1,
        "i_fe3": sn.index("FeIII") if "FeIII" in sn else -1,
        "minor_cap": float(cfg.minor_cap), "minor_flux_cap": float(cfg.minor_flux_cap),
        "width_min": float(cfg.width_min), "width_max": float(cfg.width_max),
        "fe3_width_min": float(cfg.fe3_width_min), "fe3_width_max": float(cfg.fe3_width_max),
        "fe3_width_center": float(cfg.fe3_width_center),
        "velocity_sigma_kms": float(cfg.velocity_sigma_kms), "fe3_velocity_sigma_kms": float(cfg.fe3_velocity_sigma_kms),
    }


# ---- parameter transforms --------------------------------------------------------------------

def main_fwhm(params, md):
    """Main metal-line FWHM (km/s): a sigmoid between ``width_min`` and ``width_max``."""
    return md["width_min"] + (md["width_max"] - md["width_min"]) * jax.nn.sigmoid(params["u_fwhm"])


def fe3_fwhm(params, md):
    """Fe III FWHM (km/s); ``u_fwhm_fe3 = ln(FWHM_param / center)`` as in the prototype."""
    return md["fe3_width_min"] + (md["fe3_width_max"] - md["fe3_width_min"]) * jax.nn.sigmoid(params["u_fwhm_fe3"])


def species_amplitudes(params, md):
    """Species amplitudes in the order of ``md["species_names"]``.

    Fe II is ``exp(log_amp)``. Each other species has a log ratio ``d_<species>``
    to Fe II; for Ti II, Cr II and Ni II the ratio is smoothly bounded below ``minor_cap``.
    """
    a_fe = jnp.exp(params["log_amp"])
    amps = []
    cap = md["minor_cap"]
    for i, name in enumerate(md["species_names"]):
        if i == md["i_fe"]:
            amps.append(a_fe)
            continue
        d = params[f"d_{name}"]
        if name in MINOR_SPECIES and cap > 0:
            amps.append(a_fe * cap * jax.nn.sigmoid(d - jnp.log(0.5 * cap)))
        else:
            amps.append(a_fe * jnp.exp(d))
    return jnp.stack(amps)


def _segment_mean(x, seg, n, weights=None):
    w = jnp.ones_like(x) if weights is None else weights
    return jax.ops.segment_sum(w * x, seg, n) / jnp.maximum(jax.ops.segment_sum(w, seg, n), 1.0)


def tied(th, mask, seg, n):
    """Free values keep their value; the others take the mean of the free values of their species."""
    mean_free = _segment_mean(th, seg, n, mask)
    return mask * th + (1.0 - mask) * mean_free[seg]


def minor_flux_cap(inten, md):
    """Soft cap of the Ti II, Cr II and Ni II rendered flux at ``minor_flux_cap`` x Fe II."""
    cap = md["minor_flux_cap"]
    if cap <= 0:
        return inten
    rng = md["in_fit_range"]
    f_fe = jnp.sum(inten * md["is_fe"] * rng)
    out = inten
    for key in ("is_ti", "is_cr", "is_ni"):
        if key not in md:
            continue
        ms = md[key]
        ratio = jnp.sum(inten * ms * rng) / jnp.maximum(f_fe, 1e-300)
        fac = (1.0 + (ratio / cap) ** 4) ** -0.25
        out = out * (1.0 - ms + ms * fac)
    return out


def bounded(x, md):
    """Term or multiplet log deviation after the smooth bound ``term_bound * tanh(x / term_bound)``."""
    b = md.get("term_bound")
    return x if b is None else b * jnp.tanh(x / b)


def raw_intensities(params, md):
    """Intensities with tying but without the window rule or caps (prototype ``inten_dbg``)."""
    n = md["n_species"]
    up = tied(bounded(params["th_up"], md), md["m_up"], md["up_sp"], n)
    lo = tied(bounded(params["th_lo"], md), md["m_lo"], md["lo_sp"], n)
    th_m = md["is_fe"] * md["m_mult"][md["midx"]] * bounded(params["theta"], md)[md["midx"]]
    amp = species_amplitudes(params, md)
    return amp[md["sidx"]] * md["base0"] / md["norm_s"][md["sidx"]] * jnp.exp(up[md["uidx"]] + lo[md["lidx"]] + th_m)


def line_intensities(params, md):
    """Per-line intensities exactly as rendered (window rule and caps applied)."""
    if md.get("mode") == "template":
        return jnp.exp(params["log_amp_k"]) @ md["basis"]
    n = md["n_species"]
    up_eff = tied(bounded(params["th_up"], md), md["m_up"], md["up_sp"], n)
    lo_eff = tied(bounded(params["th_lo"], md), md["m_lo"], md["lo_sp"], n)
    up_l, lo_l = up_eff[md["uidx"]], lo_eff[md["lidx"]]
    th_m = md["is_fe"] * md["m_mult"][md["midx"]] * bounded(params["theta"], md)[md["midx"]]
    pred = md["window_pred"]
    up_mean = _segment_mean(up_eff, md["up_sp"], n)
    lo_mean = _segment_mean(lo_eff, md["lo_sp"], n)
    up_l = (1 - pred) * up_l + pred * up_mean[md["sidx"]]
    lo_l = (1 - pred) * lo_l + pred * lo_mean[md["sidx"]]
    th_m = th_m * md.get("keep_theta", 1 - md["in_window"])
    amp = species_amplitudes(params, md)
    inten = amp[md["sidx"]] * md["base0"] / md["norm_s"][md["sidx"]] * jnp.exp(up_l + lo_l + th_m)
    if md.get("predict_in_windows", False):
        # Lines inside the strong-line windows are predicted from the term structure fitted elsewhere:
        # same values, but no gradient, so the data under a strong emission line can move the line
        # model and never the metal parameters (which would otherwise absorb line flux).
        inside = jnp.asarray(md["in_window"]) > 0
        inten = jnp.where(inside, jax.lax.stop_gradient(inten), inten)
    return minor_flux_cap(inten, md)


def velocity(params, key, sigma):
    """Velocity (km/s) from a standardized parameter ``key`` (prior N(0, 1))."""
    return sigma * params[key]


def render_grid(params, md, line_filter=None):
    """Rendered metal flux density on the model grid (optionally for a subset of lines)."""
    grid, vk, dv = md["grid"], md["vk"], md["dv_kms"]
    ng = grid.shape[0]
    inten = line_intensities(params, md)
    if line_filter is not None:
        inten = inten * line_filter
    v_main = velocity(params, "v_std", md["velocity_sigma_kms"])
    if md.get("mode") == "template":
        return broaden(deposit(md["line_wave"], inten, v_main, grid, dv), main_fwhm(params, md), vk, ng)
    v3 = velocity(params, "v_fe3_std", md["fe3_velocity_sigma_kms"])
    main = broaden(deposit(md["line_wave"], inten * (1 - md["is_fe3"]), v_main, grid, dv), main_fwhm(params, md), vk, ng)
    fe3 = broaden(deposit(md["line_wave"], inten * md["is_fe3"], v3, grid, dv), fe3_fwhm(params, md), vk, ng)
    return main + fe3


def render(wave_rest, params, md, line_filter=None):
    """Rendered metal flux density (per Å) at rest wavelengths ``wave_rest``; zero off the grid."""
    g = render_grid(params, md, line_filter)
    return jnp.interp(wave_rest, md["grid"], g, left=0.0, right=0.0)


def fast_masks(params, md, threshold: float = 1e-3) -> dict[str, np.ndarray]:
    """Free-parameter masks of the prototype's ``FAST_PARAMS`` rule.

    From the warm-start intensities (tying applied, no window rule or caps), a Fe II
    multiplet stays free when it carries more than ``threshold`` of the Fe II flux, and
    a term stays free when it carries more than ``threshold / 10`` of its species flux.
    The result is combined with the masks already in ``md``.
    """
    fl = np.asarray(raw_intensities(params, md))
    is_fe = np.asarray(md["is_fe"]) > 0
    fe_tot = max(fl[is_fe & (fl > 0)].sum(), 1e-300)
    n_m, n_u, n_l = len(md["m_mult"]), len(md["m_up"]), len(md["m_lo"])
    msh = np.bincount(md["midx"], fl * is_fe, minlength=n_m) / fe_tot
    sp_tot = np.bincount(md["sidx"], fl, minlength=md["n_species"])
    ush = np.bincount(md["uidx"], fl, minlength=n_u) / np.maximum(sp_tot[md["up_sp"]], 1e-300)
    lsh = np.bincount(md["lidx"], fl, minlength=n_l) / np.maximum(sp_tot[md["lo_sp"]], 1e-300)
    return {
        "m_mult": np.asarray(md["m_mult"]) * (msh > threshold),
        "m_up": np.asarray(md["m_up"]) * (ush > 0.1 * threshold),
        "m_lo": np.asarray(md["m_lo"]) * (lsh > 0.1 * threshold),
    }
