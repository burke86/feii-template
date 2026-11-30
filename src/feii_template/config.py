"""Typed configuration for the metal-line model and the fitting driver.

The defaults reproduce the prototype's run-5 batch configuration
(``code/run_bridge_batch.sh``, ``COMMON=(...)``): one kinematic zone, a 25 km/s
rendering grid, the pruned line list, free parameters only where they carry flux,
the window rule under Mg II, H-beta, H-gamma, H-delta and He II 4686, Ti II and
Cr II capped at 0.2 x Fe II in amplitude and in rendered flux, and the amplitude
anchor. Each field names the prototype environment variable it replaces.

Configurations can be written to and read from YAML (or JSON) files with
:func:`load_config` and :func:`save_config`.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

C_KMS = 299792.458
MGII_WAVE = 2798.75
HBETA_WAVE = 4862.68
HGAMMA_WAVE = 4341.68
HDELTA_WAVE = 4102.89
HEII_WAVE = 4687.02


@dataclass
class FeIIModelConfig:
    """Settings of the Fe II (plus Ti II, Cr II, Fe III) line model.

    Attributes
    ----------
    line_list : str
        ``"pruned"`` (9,819 lines, prototype ``PRUNE_KEEP=data/prune_keep.npz``),
        ``"full"`` (all 24,063 lines between 2000 and 6100 Å), or a path to an
        ``.npz`` written by ``feii-build-linelist``.
    dv_kms : float
        Spacing of the log-wavelength rendering grid in km/s (prototype ``DV``).
    grid_min, grid_max : float
        Rest-frame range of the rendering grid in Å. The prototype used
        ``LO - 250`` to ``HI + 250`` with ``LO = 2200`` and ``HI = 5900``.
    fit_range : tuple of float
        Rest-frame range in Å over which the rendered-flux cap compares minor
        species with Fe II (prototype: 2250-5850 Å).
    minor_cap : float
        Ti II and Cr II species amplitudes are smoothly bounded below
        ``minor_cap`` x the Fe II amplitude (``MINOR_CAP``). Zero switches the
        bound off.
    minor_flux_cap : float
        Ti II and Cr II rendered flux over ``fit_range`` is softly limited to
        ``minor_flux_cap`` x the Fe II flux with the factor
        (1 + (ratio / cap)^4)^(-1/4) (``MINOR_FLUX_CAP``). Zero switches the cap off.
    window_lines : tuple of float
        Rest wavelengths (Å) of the strong lines where the window rule applies
        (prototype ``MGWIN`` plus ``LINEWIN``: Mg II, H-beta, H-gamma, H-delta and
        He II 4686).
    window_kms : float
        Half-width of each window in km/s (5000).
    wide_window_lines : tuple of float
        Strong lines (rest Å) whose windows use ``wide_window_kms`` instead: the broad UV
        lines (Ly-alpha, N V, Si IV, C IV, He II 1640, C III]), whose broad wings reach about
        +-10,000 km/s. A line is only windowed if it is also in ``window_lines``.
    wide_window_kms : float
        Half-width (km/s) of the wide windows (10000).
    term_bound : float
        Smooth bound on the term-strength and multiplet log deviations: the model uses
        ``term_bound * tanh(x / term_bound)``, so no term changes a line strength by more
        than a factor of exp(term_bound) (about 20 for 3). Larger deviations are not atomic
        data errors; they let edge lines absorb strong-line wings. None turns it off.
    predict_in_windows : bool
        Lines inside the windows keep their values from the term structure but pass no
        gradient, so the data under a strong emission line cannot move the metal
        parameters (the metal emission there is a prediction, not a fit). Which term
        strengths the window lines use is set by ``window_terms``. With this option on,
        ``fe_window_all`` and ``fe_window_mgii`` are ignored. Default True.
    window_terms : {"species_mean", "own", "hybrid"}
        Term strengths of the window lines under ``predict_in_windows``.
        "species_mean" (default): every window line, of every species and in every window
        (Mg II included), uses the mean term strengths of its species and no Fe II multiplet
        deviation. "own": each line uses its own fitted terms and multiplet deviation.
        "hybrid": own terms only where each term has at least ``window_own_term_min_frac``
        of its line strength outside the windows, species mean otherwise. Own terms can
        carry boosts that window-edge lines picked up by fitting strong-line wings.
    window_own_term_min_frac : float
        Threshold of the "hybrid" rule (0.5).
    fe_window_all : bool
        Fe II lines inside every window (not only Mg II's, see ``fe_window_mgii``) use the
        species-mean term strengths, so Fe II under C IV, He II, C III], H-beta ... is
        predicted from the whole Fe II term population rather than from terms that only
        have lines inside windows. Only used with ``predict_in_windows=False``. Default False.
    fe_window_mgii : bool
        Inside the Mg II window, Fe II lines also use the species-mean term
        strengths (``FE_MGWIN``). Only used with ``predict_in_windows=False``.
    fast_params : bool
        Free multiplet deviations and term strengths only where they carry flux in
        the warm-start intensities (``FAST_PARAMS``); the others are tied to their
        species mean.
    fast_threshold : float
        Flux-share threshold of ``fast_params`` (``FAST_THR``): multiplets need more
        than this fraction of the Fe II flux, terms more than a tenth of it of their
        species flux.
    term_sigma : float
        Prior width of the Fe II and Fe III upper- and lower-term log strengths.
    term_sigma_minor : float
        Prior width of the Ti II and Cr II term log strengths (``TERM_SIG_MINOR``).
    multiplet_sigma : float
        Prior width of the Fe II per-multiplet log deviations.
    ratio_priors : dict
        Prior (log-ratio center, width) of each minor species amplitude relative
        to Fe II.
    anchor_sigma : float
        Width of the Fe II amplitude prior around the warm-start amplitude
        (``SP_ANCHOR``; the prototype also anchored the minor species, see the
        README for this difference).
    width_min, width_max : float
        Bounds (km/s) of the main metal-line FWHM, mapped by a sigmoid
        (``BOUNDED``).
    width_tie_ratio : float or None
        If set, a Gaussian penalty in ln FWHM ties the main metal FWHM to this
        ratio times the half-maximum FWHM of the fitted broad H-beta profile
        (literature ratio about 0.7-0.75). The H-beta FWHM is held fixed inside
        the penalty, so the tie moves the metals and never H-beta. None (default)
        leaves the width free between the bounds.
    width_tie_sigma : float
        Width of that penalty in ln FWHM.
    fe3_width_min, fe3_width_max, fe3_width_center, fe3_width_sigma : float
        Bounds, prior center (km/s) and prior width (in ln FWHM) of the Fe III FWHM.
    velocity_sigma_kms, fe3_velocity_sigma_kms : float
        Prior widths of the metal and Fe III velocity shifts.
    """

    line_list: str = "pruned"
    dv_kms: float = 25.0
    grid_min: float = 1950.0
    grid_max: float = 6150.0
    fit_range: tuple[float, float] = (2250.0, 5850.0)
    minor_cap: float = 0.2
    minor_flux_cap: float = 0.2
    window_lines: tuple[float, ...] = (MGII_WAVE, HBETA_WAVE, HGAMMA_WAVE, HDELTA_WAVE, HEII_WAVE)
    window_kms: float = 5000.0
    wide_window_lines: tuple[float, ...] = (1215.67, 1240.14, 1399.8, 1549.06, 1640.42, 1908.73)
    wide_window_kms: float = 10000.0
    term_bound: float | None = 3.0
    predict_in_windows: bool = True
    window_terms: str = "species_mean"
    window_own_term_min_frac: float = 0.5
    fe_window_all: bool = False
    fe_window_mgii: bool = True
    fast_params: bool = True
    fast_threshold: float = 1.0e-3
    term_sigma: float = 3.0
    term_sigma_minor: float = 3.0
    multiplet_sigma: float = 1.0
    ratio_priors: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {"CrII": (0.05, 1.0), "TiII": (0.05, 1.0), "NiII": (0.03, 1.0), "FeIII": (0.03, 1.5)}
    )
    anchor_sigma: float = 3.0
    width_min: float = 300.0
    width_max: float = 5000.0
    width_tie_ratio: float | None = None
    width_tie_sigma: float = 0.25
    fe3_width_min: float = 300.0
    fe3_width_max: float = 4000.0
    fe3_width_center: float = 1200.0
    fe3_width_sigma: float = 0.7
    velocity_sigma_kms: float = 1000.0
    fe3_velocity_sigma_kms: float = 1500.0


@dataclass
class LineModelConfig:
    """Settings of the custom broad-line component (lines jaxsedfit lacks).

    Attributes
    ----------
    mgii_hbeta_shape : bool
        Broad Mg II takes the two-component broad H-beta profile with one free
        width scale and one velocity offset (prototype ``MG_HBSHAPE``).
    mgii_scale_sigma : float
        Prior width of ln(Mg II width scale).
    mgii_offset_sigma_kms : float
        Prior width of the Mg II velocity offset.
    mgii_narrow_cap : float
        Narrow Mg II flux is smoothly bounded below this fraction of the broad
        Mg II flux (``MGNA_CAP``).
    mgii_narrow_fwhm_max : float
        Upper bound (km/s) of the narrow Mg II FWHM (sigmoid between 100 km/s and
        this value, prior centered on 500 km/s). The prototype tied narrow Mg II to
        the other narrow lines, which [O III] constrains; a custom component cannot
        see jaxsedfit's narrow kinematics, so the width is bounded instead.
    hg_hb_ratio : tuple of float
        Broad H-gamma / H-beta flux-ratio prior: (center, width in ln ratio)
        (``HGHB_PRIOR``; 0.35 within about a factor of 1.5).
    hd_hb_ratio : tuple of float or None
        Broad H-delta / H-beta total flux-ratio prior (center, width in ln ratio),
        applied by the package optimizer as a penalty. Without it broad H-delta can
        absorb Fe II blend or high-order-series flux near 4100 Å (H-delta/H-beta ran to
        about 4 in one object). The default 0.18 lies between typical broad-line values
        (0.1-0.2) and case B (0.26). None disables it.
    broad_fwhm_max : float or None
        Soft upper wall (km/s) on the FWHM of each broad H-beta-shaped component,
        applied by the package optimizer (a one-sided penalty rising over about 10% in
        FWHM). Without it the very broad component ran to 30,000-470,000 km/s and its
        line fluxes acted as a smooth continuum. None disables it.
    high_order_balmer : bool
        Add the high-order Balmer series (H-epsilon to H50) with the broad H-beta
        profile and case-B ratios x one free factor (``BALMER_FIT``).
    high_order_sigma : float
        Prior width of the ln high-order Balmer factor.
    broad_lines : dict
        Broad lines that share the two-component H-beta kinematics (name: rest Å).
    """

    mgii_hbeta_shape: bool = True
    mgii_scale_sigma: float = 0.25
    mgii_offset_sigma_kms: float = 1000.0
    mgii_narrow_cap: float = 0.3
    mgii_narrow_fwhm_max: float = 2500.0
    hg_hb_ratio: tuple[float, float] = (0.35, 0.405)
    hd_hb_ratio: tuple[float, float] | None = (0.18, 0.5)
    broad_fwhm_max: float | None = 15000.0
    high_order_balmer: bool = True
    high_order_sigma: float = 0.7
    broad_lines: dict[str, float] = field(
        default_factory=lambda: {
            "Hd": 4102.89, "Hg": 4341.68, "HeI4472": 4472.73, "HeII4686": 4687.02, "Hb": 4862.68, "HeI5877": 5877.25,
        }
    )


@dataclass
class OptimizerConfig:
    """Two-stage optimizer settings (Adam, then L-BFGS), as in the prototype.

    Stage A frees everything except the metal term strengths; stage B frees all
    parameters with a gentler Adam learning rate (prototype ``STAGE_A_KEYS``).
    """

    stage_a_adam: int = 1500
    stage_a_lbfgs: int = 1500
    stage_a_lr: float = 0.02
    stage_b_adam: int = 1500
    stage_b_lbfgs: int = 2500
    stage_b_lr: float = 0.005
    continuum_adam: int = 2000
    continuum_lbfgs: int = 1500
    continuum_lr: float = 0.02
    chunk: int = 250


def _default_ssp() -> str:
    """The DSPS SSP file: ``tempdata.h5`` in the working directory, else the author's jaxqsofit copy."""
    local = Path("tempdata.h5")
    if local.exists():
        return str(local.resolve())
    author = Path.home() / "research/jaxqsofit/tempdata.h5"
    return str(author) if author.exists() else "tempdata.h5"


@dataclass
class FitSettings:
    """Settings of the spectrum-only fitting driver.

    Attributes
    ----------
    rest_range : tuple of float
        Rest-frame wavelength range of the fitted pixels in Å (prototype ``LO``
        to ``HI``).
    fit_balmer_edge : bool
        Keep 3550-3950 Å in the fit (``BALMER_FIT``); otherwise those pixels are
        masked.
    clip_sigma : float
        Pixels deviating from a 31-pixel running median by more than this many
        sigma are dropped (the prototype's outlier filter).
    two_pass : bool
        Pass 1 fits the continuum with jaxsedfit's fixed-shape Fe II template; pass
        2 holds that continuum fixed and fits the line model (prototype
        ``CONT_FROM``).
    host : bool
        Fit the host galaxy (jaxsedfit SSP model) together with the continuum.
    host_kinematics : bool
        Fit the host stellar velocity dispersion.
    ssp_file : str
        DSPS SSP library (HDF5) for the host model (default ``tempdata.h5`` in the
        working directory; see the README for the download).
    resolving_power : float or None
        Instrumental resolving power for jaxsedfit's built-in components. None
        leaves the model unbroadened, as in the prototype.
    fit_jitter : bool
        Fit jaxsedfit's fractional spectral jitter. Off by default so the fit uses
        the quoted errors, as the prototype did.
    mode : str
        ``"learn"`` or ``"template"``.
    """

    rest_range: tuple[float, float] = (2200.0, 5900.0)
    fit_balmer_edge: bool = True
    clip_sigma: float = 6.0
    two_pass: bool = True
    host: bool = True
    host_kinematics: bool = False
    ssp_file: str = field(default_factory=lambda: _default_ssp())
    resolving_power: float | None = None
    fit_jitter: bool = False
    mode: str = "learn"
    feii: FeIIModelConfig = field(default_factory=FeIIModelConfig)
    lines: LineModelConfig = field(default_factory=LineModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)


def _coerce(cls, data: Any):
    if isinstance(data, cls) or data is None:
        return data if data is not None else cls()
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if dataclasses.is_dataclass(f.default_factory() if f.default_factory is not dataclasses.MISSING else None):
            value = _coerce(type(f.default_factory()), value)
        elif isinstance(value, list):
            value = tuple(value)
        elif isinstance(value, dict):
            value = {k: tuple(v) if isinstance(v, list) else v for k, v in value.items()}
        kwargs[f.name] = value
    return cls(**kwargs)


def settings_from_dict(data: dict) -> FitSettings:
    """Build :class:`FitSettings` from a nested mapping (missing keys keep defaults)."""
    return _coerce(FitSettings, data)


def load_config(path: str | Path) -> FitSettings:
    """Read :class:`FitSettings` from a YAML or JSON file."""
    text = Path(path).read_text()
    if str(path).endswith((".yaml", ".yml")):
        import yaml

        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    return settings_from_dict(data)


def save_config(settings: FitSettings, path: str | Path) -> None:
    """Write :class:`FitSettings` to a YAML or JSON file."""
    data = dataclasses.asdict(settings)
    if str(path).endswith((".yaml", ".yml")):
        import yaml

        def plain(obj):
            if isinstance(obj, dict):
                return {k: plain(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [plain(v) for v in obj]
            return obj

        Path(path).write_text(yaml.safe_dump(plain(data), sort_keys=False))
    else:
        Path(path).write_text(json.dumps(data, indent=2))
