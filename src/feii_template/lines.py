"""Emission-line customizations of the prototype that jaxsedfit lacks.

:func:`make_broad_line_component` returns one jaxsedfit custom broad-line component
(``kind="broad_line"``) holding:

- the broad lines that share the two-component H-beta kinematics (H-delta,
  H-gamma, He I 4472, He II 4686, H-beta, He I 5877). Each line has its own flux in
  each component; the two components share their velocities and FWHMs;
- the broad H-gamma / H-beta flux-ratio prior, by writing the H-gamma total as
  ``r x`` the H-beta total with ``r`` ~ LogNormal(ln 0.35, 0.405) and splitting it
  between the two components with a free fraction;
- broad Mg II with the H-beta profile (component fractions and FWHMs of H-beta,
  times one width scale, plus one velocity offset);
- narrow Mg II, capped below ``mgii_narrow_cap`` x broad Mg II with a smooth bound,
  with its own narrow width and shift (the prototype tied these to the other
  narrow lines; jaxsedfit's narrow kinematics are not visible to custom components);
- the high-order Balmer series H-epsilon to H50 with case-B ratios to H-beta, the
  broad H-beta profile and one free factor, rendered on a grid and broadened by FFT.

:func:`line_table` returns jaxsedfit's default line table without the rows that this
component replaces (``Hb_br``, ``Hg_br``, ``Hd_br``, ``MgII_br``, ``MgII_na``) and with
the narrow lines the prototype fitted near the Balmer edge ([Ne III] 3869, 3968,
[O III] 4363, [Fe VII] 5721).

Gaussians follow the prototype's convention: Gaussian in wavelength with
sigma = FWHM / 2.3548 / c x center. Fluxes are in the package units of
:mod:`feii_template.component` (1e-17 erg s^-1 cm^-2 x (1 + z)); the evaluator
returns f_nu in mJy.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from .component import K_FNU
from .config import C_KMS, MGII_WAVE, LineModelConfig
from .model import broaden, deposit

RH = 109677.58
REPLACED_ROWS = ("Hb_br", "Hg_br", "Hd_br", "MgII_br", "MgII_na")
EXTRA_NARROW_ROWS = ("NeIII3869", "NeIII3968", "OIII4363", "FeVII5721")
HO_GRID_DV = 25.0


def _gauss(wave, center, fwhm, flux):
    sd = fwhm / 2.3548 / C_KMS * center
    return flux * jnp.exp(-0.5 * ((wave - center) / sd) ** 2) / (jnp.sqrt(2 * jnp.pi) * sd)


def _high_order_series():
    n = np.arange(7, 51)
    wave = 1e8 / (RH * (0.25 - 1.0 / n**2))
    ratio = np.array([{7: 0.159, 8: 0.105, 9: 0.0731, 10: 0.0530}.get(int(k), 0.0530 * (10.0 / k) ** 3) for k in n])
    return wave, ratio


def _ho_grid():
    # Same grid as the metal model (the prototype rendered the series there; very broad
    # second H-beta components need the long FFT padding).
    grid = np.exp(np.arange(np.log(1950.0), np.log(6150.0), HO_GRID_DV / C_KMS))
    nfft = 1 << int(np.ceil(np.log2(len(grid) + 2000)))
    vk = np.fft.fftfreq(nfft) * nfft * HO_GRID_DV
    return grid, vk


NARROW_FWHM_MIN = 100.0


def narrow_mgii_fwhm(params, md):
    """Narrow Mg II FWHM (km/s): a sigmoid between 100 km/s and ``mgii_narrow_fwhm_max``."""
    return NARROW_FWHM_MIN + (md["mgn_fwhm_max"] - NARROW_FWHM_MIN) * jax.nn.sigmoid(params["mgn_u_fwhm"])


def _u_for_fwhm(fwhm, fmax):
    x = (fwhm - NARROW_FWHM_MIN) / (fmax - NARROW_FWHM_MIN)
    return float(np.log(x / (1 - x)))


def broad_line_parts(wave, params, md):
    """Rendered line parts (F units, per Å) at rest wavelengths ``wave``.

    Returns a dict with ``broad`` (shared-kinematics broad lines), ``mgii_broad``,
    ``mgii_narrow`` and ``high_order``.
    """
    names = md["line_names"]
    centers = md["line_centers"]
    v = jnp.stack([md["v_sigma"][0] * params["v_b_std"][0], md["v_sigma"][1] * params["v_b_std"][1]])
    fwhm = jnp.exp(params["log_fwhm_b"])
    f_hb = jnp.exp(params["log_f_hb"])
    ihb, ihg = names.index("Hb"), names.index("Hg")
    other_i = [i for i in range(len(names)) if i not in (ihb, ihg)]
    flux = [None] * len(names)
    flux[ihb] = f_hb
    flux[ihg] = jnp.exp(params["log_hg_hb"]) * jnp.sum(f_hb) * jax.nn.softmax(jnp.stack([params["hg_split"], 0.0]))
    for j, i in enumerate(other_i):
        flux[i] = jnp.exp(params["log_f_other"][j])
    broad = 0.0
    for i, c0 in enumerate(centers):
        for k in range(2):
            broad = broad + _gauss(wave, c0 * (1 + v[k] / C_KMS), fwhm[k], flux[i][k])
    out = {"broad": broad}
    f_mg = jnp.exp(params["mg_log_flux"])
    if md["mgii_hbeta_shape"]:
        frac = f_hb / jnp.sum(f_hb)
        scale = jnp.exp(params["mg_log_scale"])
        v_mg = md["mg_offset_sigma"] * params["v_mg_std"]
        mgb = sum(_gauss(wave, MGII_WAVE * (1 + (v[k] + v_mg) / C_KMS), fwhm[k] * scale, f_mg * frac[k]) for k in range(2))
    else:
        scale = jnp.exp(params["mg_log_scale"])
        v_mg = md["mg_offset_sigma"] * params["v_mg_std"]
        mgb = _gauss(wave, MGII_WAVE * (1 + v_mg / C_KMS), md["mg_default_fwhm"] * scale, f_mg)
    out["mgii_broad"] = mgb
    cap = md["mgii_narrow_cap"]
    f_na = cap * f_mg * jax.nn.sigmoid(params["mgn_u"]) if cap > 0 else jnp.exp(params["mgn_u"])
    v_n = md["narrow_v_sigma"] * params["mgn_v_std"]
    out["mgii_narrow"] = _gauss(wave, MGII_WAVE * (1 + v_n / C_KMS), narrow_mgii_fwhm(params, md), f_na)
    if md["high_order_balmer"]:
        grid, vk = md["ho_grid"], md["ho_vk"]
        ng = grid.shape[0]
        ho = 0.0
        for k in range(2):
            g = deposit(md["ho_wave"], md["ho_ratio"] * f_hb[k] * jnp.exp(params["log_ho"]), v[k], grid, HO_GRID_DV)
            ho = ho + jnp.interp(wave, grid, broaden(g, fwhm[k], vk, ng), left=0.0, right=0.0)
        out["high_order"] = ho
    else:
        out["high_order"] = jnp.zeros_like(wave)
    return out


def evaluate_broad_lines(wave, params, metadata):
    """jaxsedfit evaluator: broad-line f_nu (mJy) at rest wavelengths ``wave`` (Å)."""
    wave = jnp.asarray(wave)
    parts = broad_line_parts(wave, params, metadata)
    total = parts["broad"] + parts["mgii_broad"] + parts["mgii_narrow"] + parts["high_order"]
    return K_FNU * wave**2 * total


def make_broad_line_component(config: LineModelConfig | None = None, *, name: str = "blr", flux_loc: float = 6.0,
                              flux_sigma: float = 10.0):
    """Build the broad-line component (see the module docstring).

    ``flux_loc`` and ``flux_sigma`` set the wide Normal priors of the ln line fluxes
    (the prototype's line fluxes had flat priors).
    """
    from jaxsedfit import SpectralComponentSpec

    cfg = config or LineModelConfig()
    names = list(cfg.broad_lines)
    if "Hb" not in names or "Hg" not in names:
        raise ValueError("broad_lines must include Hb and Hg")
    n_other = len(names) - 2
    ho_wave, ho_ratio = _high_order_series()
    grid, vk = _ho_grid()
    md = {
        "line_names": tuple(names), "line_centers": tuple(float(cfg.broad_lines[n]) for n in names),
        "v_sigma": (1000.0, 2000.0), "mgii_hbeta_shape": bool(cfg.mgii_hbeta_shape),
        "mg_offset_sigma": float(cfg.mgii_offset_sigma_kms), "mg_default_fwhm": 4000.0,
        "mgii_narrow_cap": float(cfg.mgii_narrow_cap), "narrow_v_sigma": 300.0,
        "mgn_fwhm_max": float(cfg.mgii_narrow_fwhm_max),
        "high_order_balmer": bool(cfg.high_order_balmer), "ho_wave": ho_wave, "ho_ratio": ho_ratio,
        "ho_grid": grid, "ho_vk": vk,
    }
    r0, rs = cfg.hg_hb_ratio
    priors = {
        "v_b_std": dist.Normal(jnp.zeros(2), 1.0).to_event(1),
        "log_fwhm_b": dist.Normal(jnp.log(jnp.array([2000.0, 6000.0])), jnp.array([1.0, 0.7])).to_event(1),
        "log_f_hb": dist.Normal(jnp.full(2, flux_loc), flux_sigma).to_event(1),
        "log_hg_hb": dist.Normal(float(np.log(r0)), float(rs)),
        "hg_split": dist.Normal(0.0, 5.0),
        "log_f_other": dist.Normal(jnp.full((n_other, 2), flux_loc), flux_sigma).to_event(2),
        "mg_log_flux": dist.Normal(flux_loc, flux_sigma),
        "mg_log_scale": dist.Normal(0.0, float(cfg.mgii_scale_sigma)),
        "v_mg_std": dist.Normal(0.0, 1.0),
        "mgn_u": dist.Normal(0.0, flux_sigma),
        "mgn_v_std": dist.Normal(0.0, 1.0),
        "mgn_u_fwhm": dist.Normal(_u_for_fwhm(500.0, cfg.mgii_narrow_fwhm_max), 1.5),
    }
    if cfg.high_order_balmer:
        priors["log_ho"] = dist.Normal(0.0, float(cfg.high_order_sigma))
    return SpectralComponentSpec(name=name, parameter_priors=priors, evaluate=evaluate_broad_lines, kind="broad_line",
                                 metadata=md, frame="rest", flux_unit="fnu_mjy")


def default_line_init(flux: float = 300.0, config: LineModelConfig | None = None) -> dict:
    """Starting values of the broad-line component (the prototype's defaults)."""
    cfg = config or LineModelConfig()
    return {
        "v_b_std": np.zeros(2), "log_fwhm_b": np.log([2000.0, 6000.0]), "log_f_hb": np.full(2, np.log(flux)),
        "log_hg_hb": np.log(0.35), "hg_split": 0.0, "log_f_other": np.full((4, 2), np.log(flux)),
        "mg_log_flux": np.log(3.0 * flux), "mg_log_scale": 0.0, "v_mg_std": 0.0, "mgn_u": 0.0, "mgn_v_std": 0.0,
        "mgn_u_fwhm": _u_for_fwhm(500.0, cfg.mgii_narrow_fwhm_max), "log_ho": 0.0,
    }


def line_table(extra_narrow: bool = True):
    """jaxsedfit line table without the rows the broad-line component replaces."""
    from jaxsedfit import LineDefinition
    from jaxsedfit.spectral_defaults import (
        DEFAULT_ELG_NARROW_LINE_PRIOR_ROWS,
        DEFAULT_HIGH_IONIZATION_LINE_PRIOR_ROWS,
        DEFAULT_LINE_PRIOR_ROWS,
    )

    rows = [r for r in DEFAULT_LINE_PRIOR_ROWS if r["linename"] not in REPLACED_ROWS]
    if extra_narrow:
        for r in (*DEFAULT_ELG_NARROW_LINE_PRIOR_ROWS, *DEFAULT_HIGH_IONIZATION_LINE_PRIOR_ROWS):
            if r["linename"] in EXTRA_NARROW_ROWS:
                rows.append(r)
    return [LineDefinition.from_mapping(r) for r in rows]
