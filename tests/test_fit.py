"""End-to-end tests: the broad-line component and a tiny jaxsedfit fit of a synthetic spectrum."""
import pickle
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from feii_template import model as M
from feii_template.component import K_FNU, make_feii_component, reference_params
from feii_template.config import C_KMS, FitSettings, LineModelConfig, OptimizerConfig
from feii_template.lines import broad_line_parts, default_line_init, line_table, make_broad_line_component
from feii_template.linelist import LineList
from feii_template.spectra import select_pixels

PROTO = Path.home() / "research/feii_template/data"


def test_line_table_replaces_rows():
    names = {row.name for row in line_table()}
    assert not names & {"Hb_br", "Hg_br", "Hd_br", "MgII_br", "MgII_na"}
    assert {"Hb_na", "OIII5007c", "NeIII3869", "FeVII5721"} <= names


def test_hg_hb_ratio_and_mgii_cap():
    comp = make_broad_line_component()
    md = comp.metadata
    p = default_line_init()
    p.update(log_fwhm_b=np.log([2000.0, 3000.0]), log_hg_hb=np.log(0.35), hg_split=0.3, mgn_u=50.0,
             log_f_other=np.full((4, 2), -50.0))
    w = np.linspace(2500.0, 6000.0, 200001)
    parts = broad_line_parts(jnp.asarray(w), p, md)
    broad = np.asarray(parts["broad"])
    k_hg = (w > 4191) & (w < 4491)
    k_hb = (w > 4712) & (w < 5012)
    # Broad H-gamma / H-beta flux ratio equals exp(log_hg_hb).
    assert np.trapezoid(broad[k_hg], w[k_hg]) / np.trapezoid(broad[k_hb], w[k_hb]) == pytest.approx(0.35, rel=1e-3)
    # The narrow Mg II flux saturates at the cap x broad Mg II flux.
    f_mg = np.trapezoid(np.asarray(parts["mgii_broad"]), w)
    f_na = np.trapezoid(np.asarray(parts["mgii_narrow"]), w)
    assert f_na / f_mg == pytest.approx(LineModelConfig().mgii_narrow_cap, rel=1e-3)
    # The evaluator returns f_nu (mJy) = K lambda^2 x the summed parts.
    from feii_template.lines import evaluate_broad_lines

    total = sum(np.asarray(v) for v in parts.values())
    assert np.allclose(np.asarray(evaluate_broad_lines(jnp.asarray(w), p, md)), K_FNU * w**2 * total)


@pytest.mark.skipif(not (PROTO / "fitopt_line5_09d2a2d9.pkl").exists(), reason="prototype fits not available")
def test_mgii_matches_prototype():
    """H-beta-shaped broad Mg II plus the capped narrow Mg II reproduce the prototype's Mg II."""
    L = pickle.load(open(PROTO / "fitopt_line5_09d2a2d9.pkl", "rb"))
    q = L["params"]
    comp = make_broad_line_component()
    p = default_line_init()
    ib = 4  # H-beta in the prototype's BROAD list (Hd, Hg, HeI4472, HeII, Hb, HeI)
    f_br = np.exp(q["mg_log_ftot"])
    p.update(v_b_std=np.asarray(q["v_b"]) / np.array([1000.0, 2000.0]), log_fwhm_b=np.asarray(q["log_fwhm_b"]),
             log_f_hb=np.asarray(q["log_fb"])[ib], mg_log_flux=q["mg_log_ftot"], mg_log_scale=q["mg_log_scale"],
             v_mg_std=q["v_mg"] / 1000.0, mgn_v_std=q["v_n"] / 300.0,
             mgn_u=q["log_fn"][0] - np.log(0.5 * 0.3 * f_br))
    from feii_template.lines import _u_for_fwhm

    p["mgn_u_fwhm"] = _u_for_fwhm(float(np.exp(q["log_fwhm_n"])), comp.metadata["mgn_fwhm_max"])
    w = jnp.asarray(L["w"])
    parts = broad_line_parts(w, p, comp.metadata)
    mg = np.asarray(parts["mgii_broad"] + parts["mgii_narrow"])
    assert np.max(np.abs(mg - L["mg"])) < 1e-8 * np.max(L["mg"])


def _synthetic(z=0.3, snr=40.0, seed=1):
    """Power law + broad H-beta + the reference metal spectrum over rest 4300-5500 Å."""
    rng = np.random.default_rng(seed)
    wave_obs = np.exp(np.arange(np.log(4300.0 * (1 + z)), np.log(5500.0 * (1 + z)), 1.0e-4))
    wr = wave_obs / (1 + z)
    ll = LineList.load("pruned")
    comp = make_feii_component("learn", linelist=ll)
    p = {k: v for k, v in reference_params(ll).items() if k != "masks"}
    md = comp.metadata
    cont = 60.0 * (wr / 5000.0) ** -1.5
    # Metals at 15% of the continuum over 4400-5400 A, whatever the model's normalization.
    p["log_amp"] = 0.0
    fe1 = np.asarray(M.render(jnp.asarray(wr), p, md))
    k = (wr > 4400) & (wr < 5400)
    p["log_amp"] = float(np.log(0.15 * cont[k].mean() / fe1[k].mean()))
    fe = np.asarray(M.render(jnp.asarray(wr), p, md))  # package F units
    sd = 3000.0 / 2.3548 / C_KMS * 4862.68
    hb = 2500.0 * np.exp(-0.5 * ((wr - 4862.68) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    F = cont + fe + hb  # F = (1 + z)^2 f_lambda,obs
    flam = F / (1 + z) ** 2
    err = flam / snr
    flux = flam + rng.normal(0, err)
    return dict(wave=wave_obs, flux=flux, ivar=1 / err**2, z=z, synthetic=True), p, fe


def test_jaxsedfit_balmer_series_is_switched_off():
    """jaxsedfit's own series (jaxsedfit#183) is conditioned away, so broad H-delta and n >= 7 count once."""
    from numpyro import handlers

    from feii_template.fitting import (
        JAXSEDFIT_SERIES_SCALE_OFF, JAXSEDFIT_SERIES_SCALE_SITE, build_fit_config, build_problem, initial_values,
        latent_info,
    )

    z = 0.3
    wave_obs = np.exp(np.arange(np.log(3400.0 * (1 + z)), np.log(5500.0 * (1 + z)), 1.0e-4))
    flam = 60.0 * (wave_obs / (1 + z) / 5000.0) ** -1.5 / (1 + z) ** 2
    raw = dict(wave=wave_obs, flux=flam, ivar=1 / (flam / 40.0) ** 2, z=z, synthetic=True)
    s = FitSettings(rest_range=(3400.0, 5500.0), two_pass=False, host=False)
    spec = select_pixels(raw, s, object_id="synthetic")
    blr = make_broad_line_component(s.lines)
    problem = build_problem([build_fit_config(spec, s, line_component=blr, builtin_feii=True)])
    model, args = problem.model(), problem.args(0)
    sites, _ = latent_info(model, args)
    assert JAXSEDFIT_SERIES_SCALE_SITE not in sites
    values = initial_values(model, args, {}, seed=0)
    tr = handlers.trace(handlers.substitute(handlers.seed(model, 0), data=values)).get_trace(*args)
    if JAXSEDFIT_SERIES_SCALE_SITE not in tr:
        pytest.skip("this jaxsedfit has no high-order Balmer series")
    assert tr[JAXSEDFIT_SERIES_SCALE_SITE]["is_observed"]
    np.testing.assert_allclose(float(np.ravel(tr[JAXSEDFIT_SERIES_SCALE_SITE]["value"])[0]), JAXSEDFIT_SERIES_SCALE_OFF)
    series = np.asarray(tr["spectral_balmer_series_model"]["value"])
    balmer = np.asarray(tr["spectral_balmer_model"]["value"])
    assert np.max(np.abs(series)) < 1.0e-9 * max(np.max(np.abs(balmer)), 1.0e-30)


def test_metal_width_tie_moves_the_metals_only():
    """The width tie is zero at ratio x FWHM(H-beta) and has no gradient in the H-beta parameters."""
    import dataclasses

    import jax

    from feii_template.config import FeIIModelConfig
    from feii_template.fitting import custom_site, hbeta_fwhm_kms, metal_width_tie

    blr = make_broad_line_component(LineModelConfig())
    feii = make_feii_component("learn", linelist=LineList.load("pruned"))
    # One Gaussian of 3000 km/s carries the profile; the second is negligible.
    hb = {"v_b_std": jnp.zeros(2), "log_fwhm_b": jnp.log(jnp.array([3000.0, 9000.0])),
          "log_f_hb": jnp.log(jnp.array([1.0, 1.0e-8]))}
    assert abs(float(hbeta_fwhm_kms(hb, blr.metadata)) - 3000.0) < 20.0
    cfg = dataclasses.replace(FeIIModelConfig(), width_tie_ratio=0.75)
    penalty = metal_width_tie(feii, blr, cfg)
    assert metal_width_tie(feii, blr, FeIIModelConfig()) is None
    target = 0.75 * float(hbeta_fwhm_kms(hb, blr.metadata))
    x = (target - cfg.width_min) / (cfg.width_max - cfg.width_min)
    params = {custom_site(blr, k): v for k, v in hb.items()}
    params[custom_site(feii, "u_fwhm")] = jnp.asarray(np.log(x / (1 - x)))
    assert float(penalty(params)) < 1.0e-6
    params[custom_site(feii, "u_fwhm")] = jnp.asarray(3.0)  # about 4,800 km/s
    grads = jax.grad(penalty)(params)
    assert float(grads[custom_site(feii, "u_fwhm")]) > 0.0
    for k in hb:
        assert np.all(np.asarray(grads[custom_site(blr, k)]) == 0.0)


def test_hdelta_ratio_penalty():
    """The H-delta/H-beta penalty is zero at the prior center, grows away from it, and can be switched off."""
    import dataclasses

    from feii_template.fitting import combine_penalties, custom_site, hdelta_ratio_penalty

    cfg = LineModelConfig()
    blr = make_broad_line_component(cfg)
    other = [n for n in blr.metadata["line_names"] if n not in ("Hb", "Hg")]
    f_other = np.full((len(other), 2), np.log(1.0))
    f_other[other.index("Hd")] = np.log(0.18 * 10.0 / 2.0)  # total H-delta = 0.18 x total H-beta (10)
    params = {custom_site(blr, "log_f_hb"): jnp.log(jnp.array([5.0, 5.0])), custom_site(blr, "log_f_other"): jnp.asarray(f_other)}
    pen = hdelta_ratio_penalty(blr, cfg)
    assert float(pen(params)) < 1e-10
    f_other[other.index("Hd")] = np.log(4.0 * 10.0 / 2.0)  # H-delta/H-beta = 4, as in the reference object
    params[custom_site(blr, "log_f_other")] = jnp.asarray(f_other)
    assert float(pen(params)) > 15.0
    assert hdelta_ratio_penalty(blr, dataclasses.replace(cfg, hd_hb_ratio=None)) is None
    assert combine_penalties(None, None) is None
    assert float(combine_penalties(pen, None)(params)) == float(pen(params))


def test_tiny_end_to_end_fit():
    """A short single-pass jaxsedfit fit of a synthetic spectrum reaches a good chi2 and recovers the metals."""
    from feii_template.fitting import fit_spectrum

    raw, truth, fe_true = _synthetic()
    s = FitSettings(rest_range=(4300.0, 5500.0), two_pass=False, host=False,
                    lines=LineModelConfig(high_order_balmer=False),
                    optimizer=OptimizerConfig(stage_a_adam=250, stage_a_lbfgs=250, stage_b_adam=250, stage_b_lbfgs=250))
    spec = select_pixels(raw, s, object_id="synthetic")
    init = dict(truth)
    init["log_amp"] = truth["log_amp"] + 0.3  # start 35% too bright
    r = fit_spectrum(spec, s, feii_init=init, verbose=False)
    assert r.chi2_n < 1.5
    fe_fit = r.parts["fe"] * (1 + spec.z)
    k = (spec.wave_rest > 4400) & (spec.wave_rest < 5400)
    ratio = np.trapezoid(fe_fit[k], spec.wave_rest[k]) / np.trapezoid(fe_true[k], spec.wave_rest[k])
    assert 0.8 < ratio < 1.25
