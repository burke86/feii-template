"""Spectrum-only fitting with jaxsedfit: the two-pass continuum driver and the optimizer.

The model is jaxsedfit's NumPyro model (host galaxy, AGN power-law disk, Balmer
continuum, jaxsedfit's narrow-line table) plus two custom components from this
package: the metal line model (:mod:`feii_template.component`) and the broad-line
component (:mod:`feii_template.lines`). jaxsedfit's built-in Fe II is switched off
whenever the custom metal component is present (``AGNConfig.fit_feii = False``), so
iron is never counted twice.

Two-pass continuum (default):

1. Pass 1 fits everything with jaxsedfit's fixed-shape Fe II template (the
   jaxqsofit UV + optical template) in place of the line model. This sets the host,
   the power law and the Balmer continuum, as the prototype's BG92 + UV fit did.
2. Pass 2 switches the template off, adds the metal line model, holds every
   continuum parameter of pass 1 fixed, and fits the line model and the emission
   lines (prototype ``CONT_FROM``). A free continuum is degenerate with the metals.

The optimizer works on jaxsedfit's log density directly: Adam with a cosine-decay
learning rate, then L-BFGS, on the unconstrained parameters, with groups of
parameters held fixed or released in stages (the prototype's schedule). The model is
built through :class:`jaxsedfit.batched.BatchedContext`, whose model takes the
per-object arrays as arguments, so :func:`fit_spectra` compiles once for a batch of
spectra padded to a common length.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from numpyro import handlers
from numpyro.infer import init_to_median
from numpyro.infer.util import log_density

from . import model as M
from .component import K_FNU, make_feii_component, component_info, params_from_prototype, scale_amplitude
from .config import FitSettings
from .lines import default_line_init, line_table, make_broad_line_component
from .spectra import Spectrum

SITE_PREFIX = "spectral_"
# jaxsedfit (from burke86/jaxsedfit#183) adds its own high-order Balmer series to the Balmer
# component. It reads broad Balmer lines from its own line table only, so with this package's
# broad-line component it would start at broad H-delta (counting it twice) and repeat the
# series n >= 7 that the broad-line component already renders, tied to its H-beta. The
# package therefore conditions jaxsedfit's series scale to a negligible value: the site is
# observed (not a free parameter) and adds only a constant to the log density.
JAXSEDFIT_SERIES_SCALE_SITE = f"{SITE_PREFIX}balmer_series_scale"
JAXSEDFIT_SERIES_SCALE_OFF = 1.0e-12
_CONTINUUM_MODEL_KWARGS = dict(include_sed_agn_features=True, include_spectral_features=True,
                               include_spectral_lines=False, include_spectral_bal=False)


# ---- jaxsedfit configuration ---------------------------------------------------------------------

def build_fit_config(spec: Spectrum, settings: FitSettings, *, feii_component=None, line_component=None,
                     builtin_feii: bool = False, pad_to: int | None = None):
    """jaxsedfit ``FitConfig`` for a spectrum-only fit.

    Host on (``settings.host``), power law and Balmer continuum on, jaxsedfit's line
    table without the rows the broad-line component replaces, and the custom
    components. jaxsedfit's built-in Fe II is on only when ``builtin_feii`` is True
    (pass 1), and never together with the custom metal component.
    """
    from jaxsedfit import AGNConfig, FitConfig, GalaxyConfig, InferenceConfig, Observation, SpectroscopyData

    if builtin_feii and feii_component is not None:
        raise ValueError("built-in Fe II and the custom metal component would double count iron")
    agn = AGNConfig(
        fit_lines=True, tied_lines=True, fit_feii=bool(builtin_feii), fit_balmer_continuum=True, use_powerlaw_disk=True,
        line_table=line_table(),
        # SpectrumConfig(components=...) is not used: jaxsedfit re-adds those components when it copies
        # its component config with dataclasses.replace (duplicate-name error). The internal lists work.
        custom_components=(feii_component.to_internal(),) if feii_component is not None else (),
        custom_line_components=(line_component.to_internal(),) if line_component is not None else (),
    )
    cfg = FitConfig(
        observation=Observation(object_id=spec.object_id, redshift=float(spec.z)),
        spectroscopy=SpectroscopyData(wave_obs=spec.wave_obs, fluxes=spec.flux_mjy, errors=spec.err_mjy,
                                      resolving_power=settings.resolving_power, instrument="desi",
                                      aperture_diameter_arcsec=1.5),
        galaxy=GalaxyConfig(fit_host=bool(settings.host), dsps_ssp_fn=settings.ssp_file,
                            fit_host_kinematics=bool(settings.host_kinematics)),
        agn=agn,
        inference=InferenceConfig(method="map"),
    )
    cfg.output.save_result = False
    return cfg


@dataclass
class Problem:
    """A jaxsedfit model whose per-object data are arguments (for compile-once batches)."""

    bctx: Any
    contexts: list
    arrays: list
    redshift: Any

    def model(self, continuum_only: bool = False) -> Callable:
        base = self.bctx.model(**_CONTINUUM_MODEL_KWARGS) if continuum_only else self.bctx.model()
        # A no-op on jaxsedfit versions without the series (the site does not exist there).
        return handlers.condition(base, data={JAXSEDFIT_SERIES_SCALE_SITE: JAXSEDFIT_SERIES_SCALE_OFF})

    def args(self, i: int = 0):
        return ([a[i] for a in self.arrays], self.redshift[i])


def build_problem(configs: Sequence[Any], fit_jitter: bool = False) -> Problem:
    """Model contexts for one or more configs that share a model structure.

    Without ``fit_jitter`` the fractional spectral jitter is fixed at zero, so the
    likelihood uses the quoted errors (as the prototype did).
    """
    import dataclasses

    from jaxsedfit.batched import BatchedContext
    from jaxsedfit.preload import build_model_context, clear_per_object_caches, spectral_coverage_rest, usable_spectral_pixels

    # One fixed line table spanning the members' coverage (as fit_batch does), so the model does not
    # need a concrete redshift inside the compiled program. jaxsedfit's own helper cannot be used: it
    # serializes the configs, and jaxsedfit's serializer rejects vector (Independent) priors.
    covs = []
    for c in configs:
        sp = c.spectroscopy_list[0]
        covs.append(spectral_coverage_rest(np.asarray(sp.wave_obs, float), usable_spectral_pixels(sp),
                                           c.observation.redshift, c.agn.line_coverage_margin_kms))
    table = (min(cv[0] for cv in covs), max(cv[1] for cv in covs))
    configs = [copy.copy(c) for c in configs]
    for c in configs:
        c.agn = dataclasses.replace(c.agn, line_activation_rest=table)
    pad = [max(len(c.spectroscopy_list[0].wave_obs) for c in configs)] if len(configs) > 1 else None
    contexts = [build_model_context(c, spec_pad_to=pad) for c in configs]
    clear_per_object_caches()
    if not fit_jitter:
        for ctx in contexts:
            prior = dict(ctx.spectral_prior_config or {})
            prior["frac_jitter"] = {"dist": "Delta", "value": 0.0}
            prior["frac_fe_jitter"] = {"dist": "Delta", "value": 0.0}
            object.__setattr__(ctx, "spectral_prior_config", prior)
    bctx = BatchedContext(contexts)
    arrays, redshift = bctx.stack(contexts)
    return Problem(bctx=bctx, contexts=contexts, arrays=arrays, redshift=redshift)


# ---- optimizer -----------------------------------------------------------------------------------

def latent_info(model, args):
    """Latent sites and their unconstrained bijections."""
    from jaxsedfit.approximate import latent_sites, site_transforms

    sites = latent_sites(model, args)
    return sites, site_transforms(sites)


def initial_values(model, args, init: Mapping[str, Any], seed: int = 0) -> dict[str, Any]:
    """Constrained starting values: ``init`` where given, else jaxsedfit's median init."""
    def substitute(site):
        if site["name"] in init:
            return jnp.asarray(init[site["name"]])
        return init_to_median(site, num_samples=15)

    tr = handlers.trace(handlers.substitute(handlers.seed(model, seed), substitute_fn=substitute)).get_trace(*args)
    return {k: v["value"] for k, v in tr.items() if v["type"] == "sample" and not v["is_observed"]}


def trace_values(model, args, params: Mapping[str, Any]) -> dict[str, Any]:
    """All site values (deterministic sites included) of the model at ``params``."""
    tr = handlers.trace(handlers.substitute(handlers.seed(model, 0), data=dict(params))).get_trace(*args)
    return {k: v["value"] for k, v in tr.items()}


class Optimizer:
    """Adam then L-BFGS on jaxsedfit's negative log density with fixed and free site groups.

    The loss is ``-log p(data, params)`` at constrained values (MAP, as jaxsedfit's
    own MAP). Free sites are optimized in their unconstrained coordinates; the
    other latent sites are held at the given values. Compiled step functions are
    cached per (model, free set) so a batch reuses them.
    """

    def __init__(self, model, transforms: Mapping[str, Any], penalty: Callable | None = None):
        self.model = model
        self.transforms = dict(transforms)
        self.penalty = penalty  # optional extra -log prior term on the constrained site values
        self._cache: dict[Any, Any] = {}

    def _loss_fn(self, free: tuple[str, ...]):
        tf = self.transforms
        penalty = self.penalty

        def loss(u_free, fixed, args):
            params = dict(fixed)
            params.update({k: tf[k](u_free[k]) for k in free})
            value = -log_density(self.model, args, {}, params)[0]
            return value + penalty(params) if penalty is not None else value

        return loss

    def _steps(self, free: tuple[str, ...], n_adam: int, lr: float, chunk: int):
        key = (free, n_adam, lr, chunk)
        if key in self._cache:
            return self._cache[key]
        loss = self._loss_fn(free)
        sched = optax.cosine_decay_schedule(lr, max(n_adam, 1), alpha=0.01)
        adam = optax.adam(sched)
        lbfgs = optax.lbfgs()

        @jax.jit
        def adam_chunk(u, st, fixed, args):
            def body(carry, _):
                u, st = carry
                val, g = jax.value_and_grad(loss)(u, fixed, args)
                upd, st = adam.update(g, st, u)
                return (optax.apply_updates(u, upd), st), val
            (u, st), vals = jax.lax.scan(body, (u, st), None, length=chunk)
            return u, st, vals

        @jax.jit
        def lbfgs_chunk(u, st, fixed, args):
            fn = lambda q: loss(q, fixed, args)

            def body(carry, _):
                u, st = carry
                val, g = jax.value_and_grad(fn)(u)
                upd, st = lbfgs.update(g, st, u, value=val, grad=g, value_fn=fn)
                return (optax.apply_updates(u, upd), st), val
            (u, st), vals = jax.lax.scan(body, (u, st), None, length=chunk)
            return u, st, vals

        @jax.jit
        def value_grad(u, fixed, args):
            val, g = jax.value_and_grad(loss)(u, fixed, args)
            gn = jnp.sqrt(sum(jnp.sum(x**2) for x in jax.tree_util.tree_leaves(g)))
            return val, gn

        out = (adam, lbfgs, adam_chunk, lbfgs_chunk, value_grad)
        self._cache[key] = out
        return out

    def run(self, values: Mapping[str, Any], free: Sequence[str], args, *, n_adam: int, n_lbfgs: int, lr: float,
            chunk: int = 250, label: str = "", verbose: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        """Optimize ``free`` sites starting from ``values`` (constrained); return new values and a log."""
        free = tuple(sorted(k for k in free if k in self.transforms))
        tf = self.transforms
        fixed = {k: jnp.asarray(v) for k, v in values.items() if k not in free and k in tf}
        u = {k: tf[k].inv(jnp.asarray(values[k])) for k in free}
        adam, lbfgs, adam_chunk, lbfgs_chunk, value_grad = self._steps(free, n_adam, lr, chunk)
        t0 = time.time()
        losses = []
        st = adam.init(u)
        for _ in range(max(n_adam // chunk, 0)):
            u, st, vals = adam_chunk(u, st, fixed, args)
            losses.append(np.asarray(vals))
        st = lbfgs.init(u)
        for _ in range(max(n_lbfgs // chunk, 0)):
            u_new, st, vals = lbfgs_chunk(u, st, fixed, args)
            vals = np.asarray(vals)
            losses.append(vals)
            if not np.all(np.isfinite(vals)):
                break
            u = u_new
            if len(vals) > 1 and abs(vals[0] - vals[-1]) < 1e-6 * max(abs(vals[-1]), 1.0):
                break
        val, gn = value_grad(u, fixed, args)
        out = dict(values)
        out.update({k: tf[k](u[k]) for k in free})
        log = {"loss": float(val), "grad_norm": float(gn), "seconds": time.time() - t0, "n_free_sites": len(free),
               "losses": np.concatenate(losses) if losses else np.array([])}
        if verbose:
            print(f"  {label}: {len(free)} free sites, loss {float(val):.1f}, gradient norm {float(gn):.3g}, "
                  f"{log['seconds']:.0f} s", flush=True)
        return out, log


# ---- metal width tied to broad H-beta -------------------------------------------------------------

_HB_GRID_KMS = np.linspace(-25000.0, 25000.0, 5001)


def hbeta_fwhm_kms(blr_params: Mapping[str, Any], blr_metadata: Mapping[str, Any]):
    """Half-maximum FWHM (km/s) of the broad-line component's two-Gaussian H-beta profile.

    Evaluated on a 10 km/s velocity grid (accurate to about 10 km/s for one peak).
    """
    v = jnp.asarray(blr_metadata["v_sigma"]) * jnp.asarray(blr_params["v_b_std"])
    sd = jnp.exp(jnp.asarray(blr_params["log_fwhm_b"])) / 2.3548
    flux = jnp.exp(jnp.asarray(blr_params["log_f_hb"]))
    grid = jnp.asarray(_HB_GRID_KMS)
    prof = jnp.sum(flux[:, None] / sd[:, None] * jnp.exp(-0.5 * ((grid[None, :] - v[:, None]) / sd[:, None]) ** 2), axis=0)
    return jnp.sum(prof >= 0.5 * jnp.max(prof)) * (grid[1] - grid[0])


def metal_width_tie(feii, blr, cfg) -> Callable | None:
    """Penalty tying the main metal FWHM to ``cfg.width_tie_ratio`` x the broad H-beta FWHM (or None).

    The H-beta FWHM enters through ``stop_gradient``: the tie moves the metal width
    and never pulls the H-beta profile toward the metals.
    """
    if cfg.width_tie_ratio is None:
        return None
    u_site = custom_site(feii, "u_fwhm")
    blr_sites = {p: custom_site(blr, p) for p in ("v_b_std", "log_fwhm_b", "log_f_hb")}
    md_blr = blr.metadata
    wmin, wmax = float(cfg.width_min), float(cfg.width_max)
    ratio, sigma = float(cfg.width_tie_ratio), float(cfg.width_tie_sigma)

    def penalty(params):
        target = jax.lax.stop_gradient(ratio * hbeta_fwhm_kms({p: params[s] for p, s in blr_sites.items()}, md_blr))
        width = wmin + (wmax - wmin) * jax.nn.sigmoid(params[u_site])
        return 0.5 * ((jnp.log(width) - jnp.log(jnp.clip(target, wmin, wmax))) / sigma) ** 2

    return penalty


def hdelta_ratio_penalty(blr, cfg) -> Callable | None:
    """Log-normal penalty on the broad H-delta / H-beta total flux ratio (``cfg.hd_hb_ratio``), or None."""
    if cfg.hd_hb_ratio is None:
        return None
    names = list(blr.metadata["line_names"])
    other = [n for n in names if n not in ("Hb", "Hg")]
    if "Hd" not in other:
        return None
    i_hd = other.index("Hd")
    s_hb, s_other = custom_site(blr, "log_f_hb"), custom_site(blr, "log_f_other")
    center, sigma = float(cfg.hd_hb_ratio[0]), float(cfg.hd_hb_ratio[1])

    def penalty(params):
        f_hb = jnp.sum(jnp.exp(params[s_hb]))
        f_hd = jnp.sum(jnp.exp(params[s_other][i_hd]))
        return 0.5 * ((jnp.log(f_hd / f_hb) - jnp.log(center)) / sigma) ** 2

    return penalty


def broad_width_wall(blr, cfg) -> Callable | None:
    """One-sided soft wall on the broad-component FWHMs above ``cfg.broad_fwhm_max`` (or None)."""
    if cfg.broad_fwhm_max is None:
        return None
    site = custom_site(blr, "log_fwhm_b")
    log_max = float(np.log(cfg.broad_fwhm_max))

    def penalty(params):
        excess = jax.nn.softplus((jnp.asarray(params[site]) - log_max) / 0.02) * 0.02
        return 0.5 * jnp.sum((excess / 0.1) ** 2)

    return penalty


def line_penalties(blr, cfg) -> Callable | None:
    """All broad-line penalties of the package optimizer (H-delta/H-beta ratio, broad width wall)."""
    return combine_penalties(hdelta_ratio_penalty(blr, cfg), broad_width_wall(blr, cfg))


def combine_penalties(*penalties) -> Callable | None:
    """Sum of the given penalty functions (None entries ignored), or None if there are none."""
    active = [p for p in penalties if p is not None]
    if not active:
        return None
    return lambda params: sum(p(params) for p in active)


# ---- helpers on site names -----------------------------------------------------------------------

def custom_site(component, param: str) -> str:
    """jaxsedfit sample-site name of a custom component parameter."""
    return f"{SITE_PREFIX}{component.to_internal().site_name(param)}"


def component_params(values: Mapping[str, Any], component) -> dict[str, Any]:
    """Local parameters of a custom component from site values."""
    internal = component.to_internal()
    return {p: np.asarray(values[f"{SITE_PREFIX}{internal.site_name(p)}"]) for p in component.parameter_priors}


def as_sites(local: Mapping[str, Any], component) -> dict[str, Any]:
    """Site-name mapping of a component's local parameter values."""
    internal = component.to_internal()
    return {f"{SITE_PREFIX}{internal.site_name(k)}": np.asarray(v) for k, v in local.items() if k in component.parameter_priors}


def _jitter_sites(names) -> list[str]:
    return [k for k in names if "jitter" in k]


def _zero_jitter(values: dict, names) -> dict:
    out = dict(values)
    for k in _jitter_sites(names):
        out[k] = jnp.zeros_like(jnp.asarray(out[k]))
    return out


# ---- results -------------------------------------------------------------------------------------

@dataclass
class FitResult:
    """Result of :func:`fit_spectrum`.

    Model arrays are on the fitted pixels in the prototype's rest-frame units
    (1e-17 erg s^-1 cm^-2 Å^-1, x (1 + z)) so they compare directly with the
    prototype's saved fits.
    """

    object_id: str
    z: float
    wave_rest: np.ndarray
    flux: np.ndarray
    err: np.ndarray
    parts: dict[str, np.ndarray]
    values: dict[str, np.ndarray]
    feii_params: dict[str, np.ndarray]
    line_params: dict[str, np.ndarray]
    chi2: float
    n: int
    logs: dict[str, Any] = field(default_factory=dict)
    pass1: dict[str, Any] | None = None
    line_flux: np.ndarray | None = None
    line_keys: np.ndarray | None = None

    @property
    def chi2_n(self) -> float:
        return self.chi2 / self.n

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in ("object_id", "z", "wave_rest", "flux", "err", "parts", "feii_params",
                                           "line_params", "chi2", "n", "line_flux", "line_keys")}
        d["values"] = {k: np.asarray(v) for k, v in self.values.items()}
        d["logs"] = {k: {kk: vv for kk, vv in v.items() if kk != "losses"} for k, v in self.logs.items()}
        d["pass1"] = None if self.pass1 is None else {k: v for k, v in self.pass1.items() if k != "values"}
        return d

    def save(self, path) -> None:
        import pickle

        with open(path, "wb") as fh:
            pickle.dump(self.to_dict(), fh)


def _model_parts(problem: Problem, i: int, values: Mapping[str, Any], spec: Spectrum, feii=None, blr=None) -> dict:
    """Model components on the pixels, converted to the prototype's rest-frame f_lambda."""
    model = problem.model()
    args = problem.args(i)
    tv = trace_values(model, args, values)
    n = len(spec.wave_obs)
    conv = 1.0 / (K_FNU * spec.wave_obs**2) * (1 + spec.z)  # mJy -> rest-frame f_lambda (1e-17)
    get = lambda key: np.asarray(tv[key])[..., :n] * conv if key in tv else np.zeros(n)
    # Observed-frame model as the likelihood sees it (narrow lines after host-aperture capture).
    parts = {"total": get("pred_spectrum_fluxes")}
    parts["host"] = get("spec_host_model_fluxes")
    parts["power_law"] = get("spec_disk_model_fluxes") + get("spec_torus_model_fluxes")
    parts["balmer"] = get(f"{SITE_PREFIX}balmer_model")
    parts["line_broad"] = get(f"{SITE_PREFIX}line_model_broad")
    parts["line_narrow"] = get(f"{SITE_PREFIX}line_model_narrow_aperture")
    parts["feii_builtin"] = get(f"{SITE_PREFIX}feii_model")
    for key in tv:
        if key.startswith(f"{SITE_PREFIX}custom_") and key.endswith("_model"):
            parts[key[len(SITE_PREFIX):]] = get(key)
    wr = spec.wave_rest
    if feii is not None:
        md = feii.metadata
        p = component_params(values, feii)
        # Component renders in package units (x (1 + z) relative to the prototype); divide by 1 + z.
        parts["fe"] = np.asarray(M.render(jnp.asarray(wr), p, md)) / (1 + spec.z)
        info = component_info(feii)
        if md.get("mode") != "template":
            for s in info["linelist"].species_names:
                f = np.asarray(M.render(jnp.asarray(wr), p, md, jnp.asarray(info["linelist"].species_mask(s), float)))
                parts[f"fe_{s}"] = f / (1 + spec.z)
    if blr is not None:
        from .lines import broad_line_parts

        bp = broad_line_parts(jnp.asarray(wr), component_params(values, blr), blr.metadata)
        for k, v in bp.items():
            parts[f"blr_{k}"] = np.asarray(v) / (1 + spec.z)
    # Stellar + AGN continuum (host, power law, Balmer continuum): the part pass 2 holds fixed.
    parts["continuum"] = parts["host"] + parts["power_law"] + parts["balmer"]
    return parts


def _chi2(spec: Spectrum, parts: dict) -> tuple[float, int]:
    r = (spec.rest_flux - parts["total"]) / spec.rest_err
    return float(np.sum(r**2)), int(len(r))


# ---- the driver ----------------------------------------------------------------------------------

def _fe_flux_from_template(parts: dict, spec: Spectrum, fit_range) -> float:
    """Integrated Fe II flux of the pass-1 template over ``fit_range`` in package units."""
    wr = spec.wave_rest
    k = (wr > fit_range[0]) & (wr < fit_range[1])
    f = parts["feii_builtin"] * (1 + spec.z)  # package units
    return float(np.trapezoid(f[k], wr[k]))


def _pass1(problem: Problem, i: int, spec: Spectrum, blr, settings: FitSettings, line_init: Mapping, verbose=True,
           optimizers=None):
    """Continuum pass: jaxsedfit's Fe II template, host, power law, Balmer continuum, lines."""
    oc = settings.optimizer
    args = problem.args(i)
    full = problem.model()
    sites, tf = latent_info(full, args)
    init = as_sites(line_init, blr)
    values = initial_values(full, args, init, seed=i)
    if not settings.fit_jitter:
        values = _zero_jitter(values, sites)
    opt = (optimizers or {}).get("pass1")
    if opt is None:
        opt = Optimizer(full, tf, penalty=line_penalties(blr, settings.lines))
        if optimizers is not None:
            optimizers["pass1"] = opt
    free_all = [k for k in sites if settings.fit_jitter or "jitter" not in k]
    # Stage 1: continuum and template with the line amplitudes held at their starting values.
    cont_free = [k for k in free_all if not k.startswith(f"{SITE_PREFIX}line_") and "custom_line" not in k]
    values, log_a = opt.run(values, cont_free, args, n_adam=oc.continuum_adam // 2, n_lbfgs=0, lr=oc.continuum_lr,
                            chunk=oc.chunk, label="pass 1, continuum", verbose=verbose)
    values, log_b = opt.run(values, free_all, args, n_adam=oc.continuum_adam, n_lbfgs=oc.continuum_lbfgs,
                            lr=oc.continuum_lr, chunk=oc.chunk, label="pass 1, all", verbose=verbose)
    parts = _model_parts(problem, i, values, spec, blr=blr)
    chi2, n = _chi2(spec, parts)
    if verbose:
        print(f"  pass 1 (template Fe II): chi2/n {chi2 / n:.3f}", flush=True)
    return {"values": {k: np.asarray(v) for k, v in values.items()}, "parts": parts, "chi2": chi2, "n": n,
            "logs": {"continuum": log_a, "all": log_b}}


def _continuum_sites(names) -> list[str]:
    """Sites held fixed in pass 2: everything except lines, custom components and jitter."""
    return [k for k in names
            if not k.startswith(f"{SITE_PREFIX}line_") and f"{SITE_PREFIX}custom_" not in k and "jitter" not in k
            and not k.startswith(f"{SITE_PREFIX}feii_")]


def fit_spectrum(spec: Spectrum, settings: FitSettings | None = None, *, feii_init: Mapping | str | None = "reference",
                 masks: Mapping | None = None, basis=None, verbose: bool = True) -> FitResult:
    """Fit one spectrum (spectrum-only) with jaxsedfit and the metal line model.

    Parameters
    ----------
    spec : Spectrum
        Selected pixels (see :func:`feii_template.spectra.load_spectrum`).
    settings : FitSettings, optional
        Driver and model settings.
    feii_init : mapping, "reference", path or None
        Warm start of the metal model: the shipped reference fit, local parameters,
        or a prototype fit pickle (``fitopt_line5_<object>.pkl``), whose free masks
        are then reused unless ``masks`` is given.
    masks : mapping, optional
        Free-parameter masks for the metal model.
    basis : optional
        Template-mode basis (``settings.mode == "template"``).
    """
    return fit_spectra([spec], settings, feii_inits=[feii_init], masks=[masks], basis=basis, verbose=verbose)[0]


def _resolve_init(feii_init, ll, z):
    if feii_init is None or (isinstance(feii_init, str) and feii_init == "reference"):
        from .component import reference_params

        return reference_params(ll), False
    if isinstance(feii_init, (str, bytes)) or hasattr(feii_init, "__fspath__"):
        return params_from_prototype(feii_init, ll, z=z), True
    return dict(feii_init), "log_amp" in feii_init


def fit_spectra(specs: Sequence[Spectrum], settings: FitSettings | None = None, *, feii_inits=None, masks=None,
                basis=None, verbose: bool = True) -> list[FitResult]:
    """Fit several spectra with one compiled program per pass.

    The spectra are padded to a common length and fitted one after another with the
    same compiled step functions (memory stays at one object; compilation happens
    once per pass). All objects share the free-parameter masks of the metal model:
    the masks of the first object (from its warm start, or given), because the
    masks set the model structure.
    """
    from .linelist import LineList

    s = settings or FitSettings()
    specs = list(specs)
    feii_inits = list(feii_inits) if feii_inits is not None else ["reference"] * len(specs)
    masks = list(masks) if masks is not None else [None] * len(specs)
    blr = make_broad_line_component(s.lines)
    line_init = default_line_init(config=s.lines)
    ll = LineList.load(s.feii.line_list)
    t_start = time.time()

    # ---- pass 1 (continuum with the template Fe II) ----
    p1_results = [None] * len(specs)
    if s.two_pass:
        cfgs1 = [build_fit_config(sp, s, line_component=blr, builtin_feii=True) for sp in specs]
        prob1 = build_problem(cfgs1, fit_jitter=s.fit_jitter)
        cache: dict = {}
        for i, sp in enumerate(specs):
            if verbose:
                print(f"{sp.object_id}: pass 1", flush=True)
            p1_results[i] = _pass1(prob1, i, sp, blr, s, line_init, verbose=verbose, optimizers=cache)
        del prob1, cache
        jax.clear_caches()

    # ---- metal component (structure shared by the batch) ----
    inits = [_resolve_init(feii_inits[i], ll, sp.z) for i, sp in enumerate(specs)]
    if masks[0] is not None:
        use_masks = masks[0]
    elif inits[0][0].get("masks") is not None and not (isinstance(feii_inits[0], str) and feii_inits[0] == "reference"):
        use_masks = inits[0][0]["masks"]  # a prototype fit: reuse the masks that fit used
    else:
        use_masks = None  # the FAST_PARAMS rule on the first warm start
    first_init = {k: v for k, v in inits[0][0].items() if k != "masks"}
    if s.mode == "template":
        base = make_feii_component("template", basis=basis, config=s.feii, linelist=ll)
    else:
        base = make_feii_component("learn", config=s.feii, linelist=ll, init=first_init, masks=use_masks)
    md = base.metadata
    shared_masks = None if s.mode == "template" else {k: md[k] for k in ("m_mult", "m_up", "m_lo")}

    # Per-object warm starts. The Fe II amplitude follows the pass-1 template flux unless the warm start
    # is already in package units. Each object gets its own amplitude anchor (prototype SP_ANCHOR) as the
    # prior center of log_amp; the priors are per-object data of the shared program.
    locals_, comps = [], []
    for i, sp in enumerate(specs):
        init, in_pkg = inits[i]
        fe_flux = _fe_flux_from_template(p1_results[i]["parts"], sp, s.feii.fit_range) if p1_results[i] else None
        if s.mode == "template":
            k = md["basis"].shape[0]
            local = {"log_amp_k": np.full(k, np.log(max(fe_flux or 3000.0 * (1 + sp.z), 1.0) / k)),
                     "u_fwhm": init.get("u_fwhm", 0.0), "v_std": init.get("v_std", 0.0)}
            comps.append(base)
        else:
            local = {k: v for k, v in init.items() if k != "masks"}
            local["theta"] = np.asarray(local["theta"]) * md["m_mult"]
            local["th_up"] = np.asarray(local["th_up"]) * md["m_up"]
            local["th_lo"] = np.asarray(local["th_lo"]) * md["m_lo"]
            if not in_pkg:
                local = scale_amplitude(local, md, fe_flux if fe_flux is not None else 3000.0 * (1 + sp.z))
            comps.append(make_feii_component("learn", config=s.feii, linelist=ll, init=None, masks=shared_masks,
                                             log_amp_anchor=float(local["log_amp"])))
        locals_.append(local)

    cfgs2 = [build_fit_config(sp, s, feii_component=comps[i], line_component=blr, builtin_feii=False)
             for i, sp in enumerate(specs)]
    prob2 = build_problem(cfgs2, fit_jitter=s.fit_jitter)
    results = []
    cache2: dict = {}
    oc = s.optimizer
    for i, sp in enumerate(specs):
        feii = comps[i]
        if verbose:
            print(f"{sp.object_id}: pass 2 ({s.mode} mode)", flush=True)
        args = prob2.args(i)
        full = prob2.model()
        sites, tf = latent_info(full, args)
        start = {}
        if p1_results[i] is not None:
            start.update({k: v for k, v in p1_results[i]["values"].items() if k in sites})
        else:
            start.update(as_sites(line_init, blr))
        local = locals_[i]
        start.update(as_sites(local, feii))
        values = initial_values(full, args, start, seed=i)
        if not s.fit_jitter:
            values = _zero_jitter(values, sites)
        opt = cache2.get("opt")
        if opt is None:
            opt = cache2["opt"] = Optimizer(full, tf, penalty=combine_penalties(
                metal_width_tie(feii, blr, s.feii), line_penalties(blr, s.lines)))
        fixed = set(_continuum_sites(sites)) if s.two_pass else set()
        free_all = [k for k in sites if k not in fixed and (s.fit_jitter or "jitter" not in k)]
        term_sites = {custom_site(feii, p) for p in ("theta", "th_up", "th_lo") if p in feii.parameter_priors}
        stage_a = [k for k in free_all if k not in term_sites]
        logs = {}
        values, logs["stage_a"] = opt.run(values, stage_a, args, n_adam=oc.stage_a_adam, n_lbfgs=oc.stage_a_lbfgs,
                                          lr=oc.stage_a_lr, chunk=oc.chunk, label="pass 2, stage A", verbose=verbose)
        values, logs["stage_b"] = opt.run(values, free_all, args, n_adam=oc.stage_b_adam, n_lbfgs=oc.stage_b_lbfgs,
                                          lr=oc.stage_b_lr, chunk=oc.chunk, label="pass 2, stage B", verbose=verbose)
        parts = _model_parts(prob2, i, values, sp, feii=feii, blr=blr)
        chi2, n = _chi2(sp, parts)
        fp = component_params(values, feii)
        lf = np.asarray(M.line_intensities(fp, md)) / (1 + sp.z)
        res = FitResult(object_id=sp.object_id, z=sp.z, wave_rest=sp.wave_rest, flux=sp.rest_flux, err=sp.rest_err,
                        parts=parts, values={k: np.asarray(v) for k, v in values.items()}, feii_params=fp,
                        line_params=component_params(values, blr), chi2=chi2, n=n, logs=logs, pass1=p1_results[i],
                        line_flux=lf, line_keys=ll.keys)
        bp = component_params(values, blr)
        res.logs["width"] = {
            "metal_fwhm_kms": float(s.feii.width_min + (s.feii.width_max - s.feii.width_min)
                                    / (1.0 + np.exp(-float(np.ravel(fp["u_fwhm"])[0])))),
            "hbeta_fwhm_kms": float(hbeta_fwhm_kms(bp, blr.metadata)),
            "tie_ratio": s.feii.width_tie_ratio,
        }
        res.logs["anchor"] = {"log_amp_start": float(local.get("log_amp", np.nan)) if s.mode != "template" else np.nan,
                              "log_amp_prior_center": float(feii.parameter_priors["log_amp"].loc) if "log_amp" in feii.parameter_priors else np.nan}
        if verbose:
            p1 = f" (pass 1 template: {p1_results[i]['chi2'] / p1_results[i]['n']:.3f})" if p1_results[i] else ""
            print(f"{sp.object_id}: chi2/n {res.chi2_n:.3f}{p1}; {time.time() - t_start:.0f} s elapsed", flush=True)
        results.append(res)
    return results
