"""jaxsedfit custom component for the metal line model.

:func:`make_feii_component` returns a :class:`jaxsedfit.SpectralComponentSpec` with
``kind="continuum"``, ``frame="rest"`` and ``flux_unit="fnu_mjy"``.

Units. jaxsedfit passes rest-frame wavelengths (Å) to the evaluator and expects the
observed flux density in mJy. The evaluator returns::

    f_nu [mJy] = K x lambda_rest^2 x F(lambda_rest),   K = 1e-17 / 1e-26 / c[Å/s] = 3.33564e-10

where ``F`` is the rendered model in units of 1e-17 erg s^-1 cm^-2 Å^-1. For a
spectrum at redshift z, ``F = (1 + z)^2 f_lambda,obs = (1 + z) f_lambda,rest``, where
``f_lambda,rest = (1 + z) f_lambda,obs`` is the rest-frame convention of the
prototype. The redshift therefore never enters the component: the amplitudes
absorb the factor 1 + z (package amplitude = prototype amplitude x (1 + z)).

Parameters (learning mode; all are jaxsedfit sample sites named
``custom_<name>_<parameter>``):

- ``log_amp``: ln Fe II amplitude (prior Normal(anchor, ``anchor_sigma``)).
- ``d_CrII``, ``d_TiII``, ``d_FeIII``: ln amplitude ratios to Fe II.
- ``theta``: Fe II per-multiplet ln deviations (vector).
- ``th_up``, ``th_lo``: ln upper-term populations and lower-term escape factors (vectors).
- ``u_fwhm``: logit of the main FWHM between ``width_min`` and ``width_max``.
- ``v_std``: metal velocity shift in units of ``velocity_sigma_kms``.
- ``u_fwhm_fe3``, ``v_fe3_std``: the same for Fe III.

Template mode has ``log_amp_k`` (vector of K ln amplitudes), ``u_fwhm`` and ``v_std``.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from . import model as M
from .config import FeIIModelConfig
from .linelist import LineList, data_path

K_FNU = 1e-17 / 1e-26 / 2.99792458e18  # mJy per (1e-17 erg/s/cm^2/A x A^2)


def flambda_to_mjy(wave_obs, flam_1e17):
    """Convert f_lambda (1e-17 erg s^-1 cm^-2 Å^-1) at observed Å to f_nu in mJy."""
    return np.asarray(flam_1e17) * np.asarray(wave_obs) ** 2 * K_FNU


def evaluate_feii(wave, params, metadata):
    """jaxsedfit evaluator: metal-line f_nu (mJy) at rest wavelengths ``wave`` (Å)."""
    wave = jnp.asarray(wave)
    return K_FNU * wave**2 * M.render(wave, params, metadata)


def render_species(wave_rest, params, metadata, linelist: LineList):
    """Per-species rendered flux densities F (1e-17 erg s^-1 cm^-2 Å^-1) at ``wave_rest``."""
    out = {}
    for s in linelist.species_names:
        out[str(s)] = np.asarray(M.render(jnp.asarray(wave_rest), params, metadata, jnp.asarray(linelist.species_mask(s), float)))
    return out


# ---- warm starts ---------------------------------------------------------------------------------

def _map_by_name(values, names, target_names, default=0.0):
    pos = {str(n): i for i, n in enumerate(names)}
    return np.array([values[pos[str(n)]] if str(n) in pos else default for n in target_names], float)


def reference_params(linelist: LineList, path: str | Path | None = None) -> dict[str, Any]:
    """Local learning-mode parameters from a reference fit (the shipped 09d2a2d9 run-5 fit by default).

    Term vectors are matched to ``linelist`` by name (terms absent from the
    reference start at zero). The Fe II amplitude is the reference value in
    prototype units (rest-frame f_lambda); rescale with :func:`scale_amplitude`.
    The reference free-parameter masks are returned under ``"masks"``.
    """
    d = np.load(path or data_path("reference_fit.npz"))
    return _params_from_arrays(
        linelist,
        mult_names=d["mult_names"], up_names=d["up_names"], lo_names=d["lo_names"],
        theta=d["theta"], th_up=d["th_up"], th_lo=d["th_lo"], species=d["species"], log_sp=d["log_sp"],
        u_fw1=float(d["u_fw1"]), v_fe=float(d["v_fe"]), log_fwhm_fe3=float(d["log_fwhm_fe3"]), v_fe3=float(d["v_fe3"]),
        masks={k: d[k] for k in ("m_mult", "m_up", "m_lo")},
    )


def params_from_prototype(fit: str | Path | Mapping, linelist: LineList, z: float | None = None) -> dict[str, Any]:
    """Local learning-mode parameters from a prototype fit pickle (``fitopt_line5_<object>.pkl``).

    With ``z`` the Fe II amplitude is converted to package units (x (1 + z));
    without it the amplitude stays in prototype units.
    """
    L = pickle.load(open(fit, "rb")) if not isinstance(fit, Mapping) else fit
    p = L["params"]
    species = np.array(["CrII", "FeII", "FeIII", "TiII"])
    out = _params_from_arrays(
        linelist, mult_names=L["mnames"], up_names=L["unames"], lo_names=L["lnames"], theta=p["theta"],
        th_up=p["th_up"], th_lo=p["th_lo"], species=species, log_sp=p["log_sp"], u_fw1=float(p["u_fw1"]),
        v_fe=float(p["v_fe"]), log_fwhm_fe3=float(p["log_fwhm_fe3"]), v_fe3=float(p["v_fe3"]),
        masks=L.get("masks"),
    )
    if z is not None:
        out["log_amp"] = out["log_amp"] + np.log1p(z)
    return out


def _params_from_arrays(linelist, *, mult_names, up_names, lo_names, theta, th_up, th_lo, species, log_sp, u_fw1, v_fe,
                        log_fwhm_fe3, v_fe3, masks=None, cfg: FeIIModelConfig | None = None):
    cfg = cfg or FeIIModelConfig()
    species = [str(s) for s in species]
    ife = species.index("FeII")
    out = {
        "log_amp": float(log_sp[ife]),
        "theta": _map_by_name(theta, mult_names, linelist.mult_names),
        "th_up": _map_by_name(th_up, up_names, linelist.up_names),
        "th_lo": _map_by_name(th_lo, lo_names, linelist.lo_names),
        "u_fwhm": float(u_fw1),
        "v_std": float(v_fe) / cfg.velocity_sigma_kms,
        "u_fwhm_fe3": float(log_fwhm_fe3 - np.log(cfg.fe3_width_center)),
        "v_fe3_std": float(v_fe3) / cfg.fe3_velocity_sigma_kms,
    }
    for i, s in enumerate(species):
        if i != ife and s in linelist.species_names:
            out[f"d_{s}"] = float(log_sp[i] - log_sp[ife])
    # Species added after the reference fit (Ni II) start at their prior's ratio.
    for s in linelist.species_names:
        if s != "FeII":
            out.setdefault(f"d_{s}", float(np.log(cfg.ratio_priors.get(s, (0.05, 1.0))[0])))
    if masks is not None:
        out["masks"] = {
            "m_mult": _map_by_name(masks["m_mult"], mult_names, linelist.mult_names),
            "m_up": _map_by_name(masks["m_up"], up_names, linelist.up_names),
            "m_lo": _map_by_name(masks["m_lo"], lo_names, linelist.lo_names),
        }
    return out


def scale_amplitude(params: dict, metadata: Mapping, target_flux: float) -> dict:
    """Rescale ``log_amp`` so the Fe II flux over the cap range equals ``target_flux``.

    ``target_flux`` is in the same units as the rendered intensities (integrated
    F, 1e-17 erg s^-1 cm^-2 in package units), e.g. from the pass-1 template fit.
    """
    p = dict(params)
    inten = np.asarray(M.line_intensities(p, metadata))
    fe = inten * np.asarray(metadata["is_fe"]) * np.asarray(metadata["in_fit_range"])
    p["log_amp"] = float(p["log_amp"] + np.log(max(target_flux, 1e-30) / max(fe.sum(), 1e-300)))
    return p


# ---- template bases ------------------------------------------------------------------------------

def load_basis(basis, linelist: LineList) -> np.ndarray:
    """Map a line-space basis onto ``linelist`` (lines absent from the basis get zero).

    ``basis`` is an integer K (the shipped NMF basis), a path to an ``.npz`` with
    ``line_keys`` and ``H`` (K x lines), or a ``(line_keys, H)`` tuple.
    """
    if isinstance(basis, (int, np.integer)):
        d = np.load(data_path(f"nmf_basis_K{int(basis)}.npz"), allow_pickle=True)
        keys, H = d["line_keys"], d["H"]
    elif isinstance(basis, (str, Path)):
        d = np.load(basis, allow_pickle=True)
        keys, H = d["line_keys"], d["H"]
    else:
        keys, H = basis
    H = np.atleast_2d(np.asarray(H, float))
    pos = {str(k): i for i, k in enumerate(keys)}
    idx = np.array([pos.get(str(k), -1) for k in linelist.keys])
    out = np.where(idx[None, :] >= 0, H[:, np.maximum(idx, 0)], 0.0)
    return out


# ---- component factory ---------------------------------------------------------------------------

def learn_priors(metadata: Mapping, cfg: FeIIModelConfig, log_amp_anchor: float) -> dict[str, dist.Distribution]:
    """Priors of the learning-mode parameters (the prototype's ``metal_prior`` plus the anchor)."""
    priors = {
        "log_amp": dist.Normal(float(log_amp_anchor), cfg.anchor_sigma),
        "theta": dist.Normal(jnp.zeros(len(metadata["m_mult"])), cfg.multiplet_sigma).to_event(1),
        "th_up": dist.Normal(jnp.zeros(len(metadata["m_up"])), jnp.asarray(metadata["sig_up"])).to_event(1),
        "th_lo": dist.Normal(jnp.zeros(len(metadata["m_lo"])), jnp.asarray(metadata["sig_lo"])).to_event(1),
        # The prototype's bounded width had no prior; a wide Normal keeps it proper.
        "u_fwhm": dist.Normal(0.0, 5.0),
        "v_std": dist.Normal(0.0, 1.0),
        "u_fwhm_fe3": dist.Normal(0.0, cfg.fe3_width_sigma),
        "v_fe3_std": dist.Normal(0.0, 1.0),
    }
    for s in metadata["species_names"]:
        if s == "FeII":
            continue
        ratio, sigma = cfg.ratio_priors.get(s, (0.05, 1.0))
        priors[f"d_{s}"] = dist.Normal(float(np.log(ratio)), float(sigma))
    return priors


def make_feii_component(
    mode: str = "learn",
    basis=None,
    config: FeIIModelConfig | None = None,
    *,
    linelist: LineList | None = None,
    init: Mapping[str, Any] | str | None = "reference",
    masks: Mapping[str, np.ndarray] | None = None,
    log_amp_anchor: float | None = None,
    name: str = "feii",
):
    """Build the jaxsedfit component of the metal line model.

    Parameters
    ----------
    mode : {"learn", "template"}
        Learning mode fits the term model; template mode fits K amplitudes of a
        fixed line-space basis plus one width and one shift.
    basis : int, path or (line_keys, H), optional
        Template-mode basis (see :func:`load_basis`); required for ``"template"``.
    config : FeIIModelConfig, optional
        Model settings; defaults reproduce the prototype's run-5 configuration.
    linelist : LineList, optional
        Line list; defaults to ``LineList.load(config.line_list)``.
    init : mapping or "reference" or None
        Warm-start parameters (local names). With ``fast_params`` the free masks are
        computed from these intensities, as the prototype did. ``"reference"`` uses
        the shipped reference fit.
    masks : mapping, optional
        Explicit free-parameter masks (``m_mult``, ``m_up``, ``m_lo``), e.g. from a
        prototype fit; they override the ``fast_params`` rule.
    log_amp_anchor : float, optional
        Center of the Fe II amplitude prior (ln, package units). Defaults to the
        warm-start ``log_amp``.
    name : str
        Component name (jaxsedfit sites are ``custom_<name>_<parameter>``).

    Returns
    -------
    jaxsedfit.SpectralComponentSpec
        The component. Its ``metadata`` carries the static model arrays. The line
        list, the config and the warm start used are available from
        :func:`component_info`.
    """
    from jaxsedfit import SpectralComponentSpec

    cfg = config or FeIIModelConfig()
    ll = linelist or LineList.load(cfg.line_list)
    if mode not in ("learn", "template"):
        raise ValueError("mode must be 'learn' or 'template'")
    if mode == "template":
        if basis is None:
            raise ValueError("template mode needs a basis")
        H = load_basis(basis, ll)
        grid, vk = M.make_grid(cfg)
        md = {
            "mode": "template", "grid": grid, "vk": vk, "dv_kms": float(cfg.dv_kms), "line_wave": ll.wave, "basis": H,
            "is_fe": ll.is_fe.astype(float), "in_fit_range": ((ll.wave > cfg.fit_range[0]) & (ll.wave < cfg.fit_range[1])).astype(float),
            "width_min": float(cfg.width_min), "width_max": float(cfg.width_max),
            "velocity_sigma_kms": float(cfg.velocity_sigma_kms),
        }
        k = H.shape[0]
        anchor = np.log(3000.0 / k) if log_amp_anchor is None else float(log_amp_anchor)
        priors = {
            "log_amp_k": dist.Normal(jnp.full(k, anchor), 10.0).to_event(1),
            "u_fwhm": dist.Normal(0.0, 5.0),
            "v_std": dist.Normal(0.0, 1.0),
        }
        spec = SpectralComponentSpec(name=name, parameter_priors=priors, evaluate=evaluate_feii, kind="continuum",
                                     metadata=md, frame="rest", flux_unit="fnu_mjy")
        _INFO[id(spec)] = {"linelist": ll, "config": cfg, "init": None}
        return spec

    if isinstance(init, str) and init == "reference":
        init = reference_params(ll)
    init = dict(init) if init is not None else None
    md0 = M.build_metadata(ll, cfg)
    if masks is None and cfg.fast_params and init is not None:
        masks = M.fast_masks({k: v for k, v in init.items() if k != "masks"}, md0, cfg.fast_threshold)
    md = M.build_metadata(ll, cfg, masks=masks)
    md["mode"] = "learn"
    if log_amp_anchor is None:
        log_amp_anchor = float(init["log_amp"]) if init is not None else float(np.log(3000.0))
    priors = learn_priors(md, cfg, log_amp_anchor)
    spec = SpectralComponentSpec(name=name, parameter_priors=priors, evaluate=evaluate_feii, kind="continuum",
                                 metadata=md, frame="rest", flux_unit="fnu_mjy")
    if init is not None:
        init = {k: v for k, v in init.items() if k != "masks"}
        # Tied entries have no effect on the model; start them at zero so their priors do not move them.
        init["theta"] = np.asarray(init["theta"]) * md["m_mult"]
        init["th_up"] = np.asarray(init["th_up"]) * md["m_up"]
        init["th_lo"] = np.asarray(init["th_lo"]) * md["m_lo"]
        for k in md["species_names"]:
            if k != "FeII":
                init.setdefault(f"d_{k}", float(np.log(cfg.ratio_priors.get(k, (0.05, 1.0))[0])))
    _INFO[id(spec)] = {"linelist": ll, "config": cfg, "init": init}
    return spec


_INFO: dict[int, dict[str, Any]] = {}


def component_info(spec) -> dict[str, Any]:
    """Line list, model config and warm start used to build a component (same Python session)."""
    return _INFO[id(spec)]


def free_counts(metadata: Mapping) -> dict[str, int]:
    """Numbers of free multiplet deviations and term strengths."""
    return {k: int(np.asarray(metadata[k]).sum()) for k in ("m_mult", "m_up", "m_lo")}
