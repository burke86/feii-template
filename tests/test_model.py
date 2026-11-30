"""Tests of the metal line model: rendering, window rule, caps, template mode, prototype parity."""
import pickle
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from feii_template import model as M
from feii_template.component import (K_FNU, evaluate_feii, load_basis, make_feii_component, params_from_prototype,
                                     reference_params)
from feii_template.config import C_KMS, FeIIModelConfig
from feii_template.linelist import LineList

PROTO = Path.home() / "research/feii_template/data"


def _params(md, **kw):
    p = {
        "log_amp": 0.0, "theta": jnp.zeros(len(md["m_mult"])), "th_up": jnp.zeros(len(md["m_up"])),
        "th_lo": jnp.zeros(len(md["m_lo"])), "u_fwhm": 0.0, "v_std": 0.0, "u_fwhm_fe3": 0.0, "v_fe3_std": 0.0,
    }
    for s in md["species_names"]:
        if s != "FeII":
            p[f"d_{s}"] = np.log(0.05)
    p.update(kw)
    return p


def _toy_list():
    # One Fe II line outside every window, one Fe II and one Ti II line inside the Mg II window,
    # one Ti II line outside, and one Cr II and one Fe III line.
    wave = np.array([4500.0, 2800.0, 2805.0, 4600.0, 5300.0, 5100.0])
    mult = np.array(["FeII:a-FeII:b", "FeII:c-FeII:d", "TiII:a-TiII:z", "TiII:a-TiII:z", "CrII:a-CrII:b", "FeIII:a-FeIII:b"])
    return LineList(wave=wave, loggf=np.zeros(6), elo=np.zeros(6), eup=np.ones(6), mult=mult)


def test_render_known_line():
    """A single line renders as a Gaussian with the right flux, center and FWHM."""
    ll = LineList(wave=np.array([4500.0]), loggf=np.array([0.0]), elo=np.zeros(1), eup=np.ones(1),
                  mult=np.array(["FeII:a-FeII:b"]))
    cfg = FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0)
    md = M.build_metadata(ll, cfg)
    fwhm_target, v = 2000.0, 300.0
    u = np.log((fwhm_target - cfg.width_min) / (cfg.width_max - fwhm_target))
    p = {"log_amp": np.log(100.0), "theta": jnp.zeros(len(md["m_mult"])), "th_up": jnp.zeros(1), "th_lo": jnp.zeros(1),
         "u_fwhm": u, "v_std": v / cfg.velocity_sigma_kms, "u_fwhm_fe3": 0.0, "v_fe3_std": 0.0}
    w = np.linspace(4400.0, 4600.0, 20001)
    f = np.asarray(M.render(jnp.asarray(w), p, md))
    assert np.trapezoid(f, w) == pytest.approx(100.0, rel=2e-3)
    center = 4500.0 * (1 + v / C_KMS)
    # The profile is Gaussian in ln(lambda): its flux-weighted mean ln(lambda) sits at the shifted center.
    assert np.exp(np.sum(np.log(w) * f) / np.sum(f)) == pytest.approx(center, abs=0.1)  # within a third of a 25 km/s grid cell
    above = w[f >= 0.5 * f.max()]
    assert (above.max() - above.min()) / center * C_KMS == pytest.approx(fwhm_target, rel=0.02)
    # The jaxsedfit evaluator returns f_nu in mJy: K lambda^2 F.
    fnu = np.asarray(evaluate_feii(jnp.asarray(w), p, md))
    assert np.allclose(fnu, K_FNU * w**2 * f)


def test_window_rule():
    """Legacy rule (predict_in_windows off): inside the Mg II window, minor species and Fe II use species-mean
    terms and Fe II loses theta."""
    ll = _toy_list()
    cfg = FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0, predict_in_windows=False, term_bound=None)
    md = M.build_metadata(ll, cfg)
    base = np.asarray(M.line_intensities(_params(md), md))
    up = list(ll.up_names)
    th_up = np.zeros(len(up))
    th_up[up.index("TiII:z")] = 2.0  # the only Ti II upper term: its species mean is also 2
    th_up[up.index("FeII:d")] = 1.0  # Fe II term of the line under Mg II
    theta = np.zeros(len(ll.mult_names))
    theta[list(ll.mult_names).index("FeII:c-FeII:d")] = 1.5
    theta[list(ll.mult_names).index("FeII:a-FeII:b")] = 0.7
    got = np.asarray(M.line_intensities(_params(md, th_up=jnp.asarray(th_up), theta=jnp.asarray(theta)), md))
    ratio = got / base
    # Fe II outside the windows: multiplet deviation applies.
    assert ratio[0] == pytest.approx(np.exp(0.7))
    # Fe II under Mg II: no multiplet deviation, term replaced by the Fe II species mean (1.0 / 2 terms).
    assert ratio[1] == pytest.approx(np.exp(0.5))
    # Ti II inside and outside: the Ti II mean equals the term value here.
    assert ratio[2] == pytest.approx(np.exp(2.0)) and ratio[3] == pytest.approx(np.exp(2.0))
    # Without the Fe II rule under Mg II, the Fe II line keeps its own term (but still no theta).
    md2 = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0, fe_window_mgii=False,
                                               predict_in_windows=False, term_bound=None))
    got2 = np.asarray(M.line_intensities(_params(md2, th_up=jnp.asarray(th_up), theta=jnp.asarray(theta)), md2))
    assert got2[1] / base[1] == pytest.approx(np.exp(1.0))


def test_lines_in_windows_are_predictions_without_gradient():
    """With predict_in_windows, window lines whose terms are constrained outside the windows keep their own terms
    and multiplet deviation (here every line: threshold 0) but pass no gradient to the metal parameters."""
    import jax

    ll = _toy_list()
    on = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0, predict_in_windows=True,
                                              window_terms="own"))
    off = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0, predict_in_windows=False))
    p = _params(on)
    p["theta"] = jnp.linspace(-1.0, 1.0, len(ll.mult_names))
    p["th_up"] = jnp.linspace(-2.0, 2.0, len(ll.up_names))
    assert not np.allclose(np.asarray(M.line_intensities(p, off)), np.asarray(M.raw_intensities(p, off)))
    np.testing.assert_allclose(np.asarray(M.line_intensities(p, on)), np.asarray(M.raw_intensities(p, on)), rtol=1e-12)
    assert np.all(np.asarray(on["window_pred"]) == 0.0)
    inside = jnp.asarray(on["in_window"])
    assert float(jnp.sum(inside)) > 0 and float(jnp.sum(1 - inside)) > 0
    g_on = jax.grad(lambda q: jnp.sum(M.line_intensities(q, on) * inside))(p)
    g_off = jax.grad(lambda q: jnp.sum(M.line_intensities(q, off) * inside))(p)
    for k in ("th_up", "th_lo", "log_amp"):
        if k in p:
            assert np.all(np.asarray(g_on[k]) == 0.0)
    assert any(np.any(np.asarray(g_off[k]) != 0.0) for k in ("th_up", "th_lo", "log_amp") if k in p)
    # Lines outside the windows still constrain the parameters.
    g_out = jax.grad(lambda q: jnp.sum(M.line_intensities(q, on) * (1 - inside)))(p)
    assert any(np.any(np.asarray(g_out[k]) != 0.0) for k in ("th_up", "th_lo", "log_amp") if k in p)


def test_window_term_rules():
    """Default: every window line takes the species mean and no multiplet deviation. "hybrid": a window line keeps
    its own terms only if the terms have enough line strength outside the windows."""
    ll0 = _toy_list()
    dflt = M.build_metadata(ll0, FeIIModelConfig())
    assert np.array_equal(np.asarray(dflt["window_pred"]), np.asarray(dflt["in_window"]))
    assert np.array_equal(np.asarray(dflt["keep_theta"]), 1.0 - np.asarray(dflt["in_window"]))
    with pytest.raises(ValueError):
        M.build_metadata(ll0, FeIIModelConfig(window_terms="mean"))
    ll = _toy_list()
    md = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0, predict_in_windows=True,
                                              window_terms="hybrid", window_own_term_min_frac=0.5))
    lw = np.asarray(ll.wave)
    pred, keep = np.asarray(md["window_pred"]), np.asarray(md["keep_theta"])
    i_fe = int(np.where(lw == 2800.0)[0][0])  # Fe II terms c and d have lines only inside the Mg II window
    assert pred[i_fe] == 1.0 and keep[i_fe] == 0.0
    assert np.all(pred[np.asarray(md["in_window"]) == 0] == 0.0)
    assert np.all(keep[np.asarray(md["in_window"]) == 0] == 1.0)
    md0 = M.build_metadata(ll, FeIIModelConfig(predict_in_windows=True, window_terms="own"))
    assert np.all(np.asarray(md0["window_pred"]) == 0.0)


def test_term_bound_and_wide_windows():
    """Term deviations saturate at term_bound; wide windows apply to the listed broad UV lines only."""
    ll = _toy_list()
    md = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0, term_bound=3.0))
    base = np.asarray(M.raw_intensities(_params(md), md))
    i_out = int(np.where(np.asarray(ll.wave) == 4500.0)[0][0])
    theta = np.zeros(len(ll.mult_names))
    theta[list(ll.mult_names).index("FeII:a-FeII:b")] = 50.0
    got = np.asarray(M.raw_intensities(_params(md, theta=jnp.asarray(theta)), md))
    assert got[i_out] / base[i_out] == pytest.approx(np.exp(3.0), rel=1e-6)
    lw = np.array([1549.06 * (1 + 7000 / 299792.458)])
    one = LineList(wave=lw, loggf=np.zeros(1), elo=np.zeros(1), eup=np.ones(1), mult=np.array(["FeII:a-FeII:b"]))
    wide = M.build_metadata(one, FeIIModelConfig(window_lines=(1549.06,), grid_min=1400.0, grid_max=1700.0,
                                                 fit_range=(1450.0, 1650.0)))
    narrow = M.build_metadata(one, FeIIModelConfig(window_lines=(1549.06,), wide_window_lines=(), grid_min=1400.0,
                                                   grid_max=1700.0, fit_range=(1450.0, 1650.0)))
    assert wide["in_window"][0] == 1.0 and narrow["in_window"][0] == 0.0


def test_tied_terms_take_species_mean():
    ll = _toy_list()
    md = M.build_metadata(ll, FeIIModelConfig(), masks={"m_mult": np.ones(len(ll.mult_names)),
                                                        "m_up": np.array([1.0 if u != "FeII:d" else 0.0 for u in ll.up_names]),
                                                        "m_lo": np.ones(len(ll.lo_names))})
    th = np.zeros(len(ll.up_names))
    th[list(ll.up_names).index("FeII:b")] = 3.0
    th[list(ll.up_names).index("FeII:d")] = -5.0  # tied: ignored, replaced by the free Fe II mean (3.0)
    eff = np.asarray(M.tied(jnp.asarray(th), jnp.asarray(md["m_up"]), md["up_sp"], md["n_species"]))
    assert eff[list(ll.up_names).index("FeII:d")] == pytest.approx(3.0)


def test_amplitude_and_flux_caps():
    ll = _toy_list()
    md = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.2, minor_flux_cap=0.0))
    sn = list(md["species_names"])
    for d in (-5.0, 0.0, 5.0, 20.0):
        amp = np.asarray(M.species_amplitudes(_params(md, d_TiII=d), md))
        assert amp[sn.index("TiII")] / amp[sn.index("FeII")] < 0.2
    # Far below the cap the amplitude ratio is nearly exp(d)... and saturates at the cap from below.
    amp = np.asarray(M.species_amplitudes(_params(md, d_TiII=20.0), md))
    assert amp[sn.index("TiII")] / amp[sn.index("FeII")] == pytest.approx(0.2, rel=1e-6)
    # Rendered-flux cap: factor (1 + (r / cap)^4)^(-1/4) on Ti II.
    md = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.2))
    md_off = M.build_metadata(ll, FeIIModelConfig(minor_cap=0.0, minor_flux_cap=0.0))
    for d in (np.log(0.01), np.log(1.0), np.log(10.0)):
        raw = np.asarray(M.line_intensities(_params(md_off, d_TiII=d), md_off))
        cap = np.asarray(M.line_intensities(_params(md, d_TiII=d), md))
        rng = np.asarray(md["in_fit_range"])
        fe, ti = ll.species == "FeII", ll.species == "TiII"
        r = (raw * ti * rng).sum() / (raw * fe * rng).sum()
        fac = (1 + (r / 0.2) ** 4) ** -0.25
        assert np.allclose(cap[ti], raw[ti] * fac) and np.allclose(cap[fe], raw[fe])
        assert (cap * ti * rng).sum() / (cap * fe * rng).sum() <= 0.2 + 1e-9


def test_template_equals_learning():
    """Template mode with a K = 1 basis made from a fit's own intensities reproduces learning mode."""
    ll = LineList.load("pruned")
    init = reference_params(ll)
    comp = make_feii_component("learn", linelist=ll, init=init)
    md = comp.metadata
    p = {k: v for k, v in init.items() if k != "masks"}
    p["theta"] = np.asarray(p["theta"]) * md["m_mult"]
    p["th_up"] = np.asarray(p["th_up"]) * md["m_up"]
    p["th_lo"] = np.asarray(p["th_lo"]) * md["m_lo"]
    # Template mode has one width and shift for every line: give Fe III the main width and shift.
    cfg = FeIIModelConfig()
    fw = float(M.main_fwhm(p, md))
    x = (fw - cfg.fe3_width_min) / (cfg.fe3_width_max - cfg.fe3_width_min)
    p["u_fwhm_fe3"] = np.log(x / (1 - x))
    p["v_fe3_std"] = p["v_std"] * cfg.velocity_sigma_kms / cfg.fe3_velocity_sigma_kms
    inten = np.asarray(M.line_intensities(p, md))
    fe_tot = inten[ll.is_fe].sum()
    tmpl = make_feii_component("template", basis=(ll.keys, (inten / fe_tot)[None, :]), linelist=ll)
    pt = {"log_amp_k": jnp.asarray([np.log(fe_tot)]), "u_fwhm": p["u_fwhm"], "v_std": p["v_std"]}
    w = jnp.linspace(2250.0, 5850.0, 5000)
    a = np.asarray(evaluate_feii(w, p, md))
    b = np.asarray(evaluate_feii(w, pt, tmpl.metadata))
    assert np.max(np.abs(a - b)) < 1e-9 * np.max(np.abs(a))


def test_shipped_basis_maps_onto_linelist():
    ll = LineList.load("pruned")
    H = load_basis(3, ll)
    assert H.shape == (3, len(ll))
    assert np.allclose(H[:, ll.is_fe].sum(1), 1.0, rtol=1e-4)


@pytest.mark.skipif(not (PROTO / "fitopt_line5_09d2a2d9.pkl").exists(), reason="prototype fits not available")
def test_prototype_parity():
    """The package renders the prototype's saved run-5 fit to machine precision."""
    L = pickle.load(open(PROTO / "fitopt_line5_09d2a2d9.pkl", "rb"))
    ll = LineList.load("pruned")
    p = params_from_prototype(L, ll)
    md = M.build_metadata(ll, FeIIModelConfig(), masks=p.pop("masks"))
    fe = np.asarray(M.render(jnp.asarray(L["w"]), p, md))
    assert np.max(np.abs(fe - L["fe"])) < 1e-10 * np.max(L["fe"])
    for s in ll.species_names:
        f = np.asarray(M.render(jnp.asarray(L["w"]), p, md, jnp.asarray(ll.species_mask(s), float)))
        assert np.max(np.abs(f - L[f"fe_{s}"])) < 1e-10 * np.max(np.abs(L["fe"]))
