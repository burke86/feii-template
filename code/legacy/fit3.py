"""Fit one quasar spectrum with the constrained metal line model or the BG92 + UV templates.

Changes from fit1.py:
- Mg II follows jaxsedfit's default line table: MgII_br at 2798.75 A with two Gaussians, each with its
  own width (sigma 0.004-0.05 in ln lambda) and shift (|shift| < 0.015 in ln lambda), plus MgII_na tied
  to the narrow-line kinematics.
- Windows around the primary lines (Mg II, Hbeta, Hgamma, Hdelta, He II 4686, [O III]). A metal-line
  parameter (multiplet deviation, upper-term population, lower-term escape) with more than half of its
  baseline flux inside the windows is fixed at its baseline: the emission under those lines is predicted
  from the term structure fitted elsewhere, not fitted freely.
- Cr II and Ti II amplitudes have priors that keep them minor relative to Fe II; Fe III has its own
  width and shift. All other metal lines share one width and shift (no UV / optical split).
- The Balmer-edge region stays masked (high-order Balmer lines not modeled yet).

fit3.py additions: the Balmer-edge region is fitted. High-order Balmer lines (H-epsilon = n 7 up to n 50)
share the broad H-beta profile, with case-B flux ratios to H-beta times one free factor, and blend into the
Balmer continuum at 3646 A. Narrow [O II] 3728, [Ne III] 3869 / 3968, H-gamma and H-delta added.

Usage: fit3.py <spectrum pickle name in data/> <line|bg92> <output tag>
"""
import os, sys, pickle
import numpy as np
import jax, jax.numpy as jnp, optax
from scipy.ndimage import median_filter
jax.config.update("jax_enable_x64", True)
C = 299792.458
D = "/Users/colinburke/research/feii_template"
sid, mode, tag = sys.argv[1], sys.argv[2], sys.argv[3]
s = pickle.load(open(f"{D}/data/{sid}.pkl", "rb"))
LO, HI = 2200.0, 5900.0
rw = s["wave"] / (1 + s["z"]); f = s["flux"] * (1 + s["z"]); iv = s["ivar"] / (1 + s["z"]) ** 2
m = (iv > 0) & (rw > LO) & (rw < HI)
w, y, sig = rw[m], f[m], 1 / np.sqrt(iv[m])
if not s.get("synthetic", False):
    good = np.abs(y - median_filter(y, 31)) < 6 * sig
    w, y, sig = w[good], y[good], sig[good]
w, y, sig = jnp.asarray(w), jnp.asarray(y), jnp.asarray(sig)

DV = 10.0
grid_np = np.exp(np.arange(np.log(LO - 250), np.log(HI + 250), DV / C)); NG = len(grid_np); grid = jnp.asarray(grid_np)
NFFT = 1 << int(np.ceil(np.log2(NG + 2000))); vk = (jnp.fft.fftfreq(NFFT) * NFFT) * DV
def broaden(spec_grid, fwhm):
    ker = jnp.exp(-0.5 * (vk / (fwhm / 2.3548)) ** 2); ker = ker / ker.sum()
    return jnp.fft.irfft(jnp.fft.rfft(spec_grid, NFFT) * jnp.fft.rfft(ker), NFFT)[:NG]
def deposit(lw, inten, v):
    x = jnp.log(lw * (1 + v / C) / grid_np[0]) / (DV / C); i0 = jnp.floor(x).astype(int); fr = x - i0
    g = jnp.zeros(NG).at[i0].add(inten * (1 - fr)).at[i0 + 1].add(inten * fr)
    return g / (grid * (DV / C))

# ---- emission lines ---------------------------------------------------------------------------
MGII = 2798.75
BROAD = {"Hd": 4102.89, "Hg": 4341.68, "HeI4472": 4472.73, "HeII": 4687.02, "Hb": 4862.68, "HeI": 5877.25}  # shared Balmer-like broad kinematics
NARROW = {"MgII_na": MGII, "NeV": 3426.84, "OII3728": 3728.48, "NeIII3869": 3869.86, "NeIII3968": 3968.59, "Hd_na": 4102.89, "Hg_na": 4341.68, "OIII4363": 4364.44, "Hb_na": 4862.68, "OIII4959": 4960.30, "OIII5007": 5008.24, "FeVII": 5722.30}
def gauss(wave, center, fwhm, flux):
    sd = fwhm / 2.3548 / C * center
    return flux * jnp.exp(-0.5 * ((wave - center) / sd) ** 2) / (jnp.sqrt(2 * jnp.pi) * sd)
def gauss_ln(wave, center, sig_ln, shift_ln, flux):  # jaxsedfit convention: Gaussian in ln(lambda)
    x = jnp.log(wave) - (jnp.log(center) + shift_ln)
    return flux * jnp.exp(-0.5 * (x / sig_ln) ** 2) / (jnp.sqrt(2 * jnp.pi) * sig_ln * wave)
def balmer_raw(l):
    b = 1 / l ** 5 / (jnp.exp(1.4388e8 / (l * 15000.0)) - 1)
    return jnp.where(l < 3646.0, b * (1 - jnp.exp(-(l / 3646.0) ** 3)), 0.0)
BC_GRID = balmer_raw(grid) / balmer_raw(jnp.asarray(3000.0))
SIG_MIN, SIG_MAX, SHIFT_MAX = 0.004, 0.05, 0.015  # jaxsedfit BROAD_LINE_WIDTH and BROAD_MAX_LOG_SHIFT
def mgii_broad(p, wave):
    sig_ln = SIG_MIN + (SIG_MAX - SIG_MIN) * jax.nn.sigmoid(p["mg_u_sig"]); sh = SHIFT_MAX * jnp.tanh(p["mg_u_shift"])
    return sum(gauss_ln(wave, MGII, sig_ln[k], sh[k], jnp.exp(p["mg_log_f"][k])) for k in range(2))

# ---- primary-line windows (rest A) ------------------------------------------------------------
RH = 109677.58  # cm^-1
def balmer_wave(n): return 1e8 / (RH * (0.25 - 1.0 / n ** 2))  # vacuum A
N_HO = np.arange(7, 51)
HO_WAVE = balmer_wave(N_HO)
# case B flux ratios to H-beta (T = 1e4 K): H-eps 0.159, H8 0.105, H9 0.0731, H10 0.0530, then ~ n^-3
HO_RATIO = np.array([{7: 0.159, 8: 0.105, 9: 0.0731, 10: 0.0530}.get(n, 0.0530 * (10.0 / n) ** 3) for n in N_HO])
WINDOWS = [(MGII, 4000.0), (4862.68, 4000.0), (4341.68, 3000.0), (4102.89, 3000.0), (4687.02, 3000.0), (4960.30, 800.0), (5008.24, 800.0),
           (balmer_wave(7), 3000.0), (balmer_wave(8), 3000.0), (3728.48, 800.0), (3869.86, 800.0)]
def in_window(lam):
    out = np.zeros(len(lam), bool)
    for c0, dv in WINDOWS: out |= np.abs(lam - c0) < c0 * dv / C
    return out

# ---- Fe II and other metals -------------------------------------------------------------------
if mode == "line":
    files = ["lines_FeII_hot", "lines_TiII", "lines_CrII", "lines_FeIII"]
    parts = [np.load(f"{D}/data/{fn}.npz") for fn in files]; cat = lambda key: np.concatenate([P[key] for P in parts])
    lwave, lgf_np, mult_np = cat("wave"), cat("loggf"), cat("mult")
    k = (lwave > LO - 200) & (lwave < HI + 200); lwave, lgf_np, mult_np = lwave[k], lgf_np[k], mult_np[k]
    spec_np = np.array([mm.split(":")[0] for mm in mult_np]); snames, sidx_np = np.unique(spec_np, return_inverse=True)
    lo_t = np.array([mm.split("-")[0] for mm in mult_np]); up_t = np.array([mm.split("-", 1)[1] for mm in mult_np])
    lnames, lidx_np = np.unique(lo_t, return_inverse=True); unames, uidx_np = np.unique(up_t, return_inverse=True)
    is_fe = spec_np == "FeII"; mnames, midx_np = np.unique(np.where(is_fe, mult_np, "other"), return_inverse=True)
    base0_np = 10 ** lgf_np / (lwave / 4500.0) ** 3
    norm_s = np.bincount(sidx_np, base0_np)
    SP_INIT = {"FeII": 3000.0, "CrII": 150.0, "TiII": 150.0, "FeIII": 90.0}
    sp0 = np.log([SP_INIT[sn] for sn in snames])
    bl = np.exp(sp0[sidx_np]) * base0_np / norm_s[sidx_np]  # baseline line fluxes (all deviations zero)
    inw = in_window(lwave)
    def free_mask(idx, n, restrict=None):
        tot = np.bincount(idx, bl * (restrict if restrict is not None else 1.0), minlength=n)
        win = np.bincount(idx, bl * inw * (restrict if restrict is not None else 1.0), minlength=n)
        frac = np.where(tot > 0, win / np.maximum(tot, 1e-300), 1.0)
        return (frac <= 0.5).astype(float), frac
    m_mult, f_mult = free_mask(midx_np, len(mnames), is_fe.astype(float)); m_mult[list(mnames).index("other")] = 0.0
    m_up, f_up = free_mask(uidx_np, len(unames)); m_lo, f_lo = free_mask(lidx_np, len(lnames))
    if os.environ.get("NOFIX") == "1":
        m_mult = np.ones_like(m_mult); m_mult[list(mnames).index("other")] = 0.0; m_up = np.ones_like(m_up); m_lo = np.ones_like(m_lo)
    print(f"{len(lwave)} lines; species {list(snames)}; fixed (>50% of flux under primary lines): "
          f"{int((m_mult == 0).sum()) - 1}/{len(mnames) - 1} Fe II multiplets, {int((m_up == 0).sum())}/{len(unames)} upper terms, {int((m_lo == 0).sum())}/{len(lnames)} lower terms")
    print("  fraction of baseline metal flux inside the windows: %.3f" % (np.sum(bl * inw) / np.sum(bl)))
    lw, base0, lidx, uidx, midx, sidx = (jnp.asarray(a) for a in (lwave, base0_np, lidx_np, uidx_np, midx_np, sidx_np))
    norm_sj = jnp.asarray(norm_s); fe_mask = jnp.asarray(is_fe.astype(float)); m_mult, m_up, m_lo = map(jnp.asarray, (m_mult, m_up, m_lo))
    is_fe3 = jnp.asarray((spec_np == "FeIII").astype(float))
    IFE, ICR, ITI, IFE3 = (list(snames).index(x) for x in ("FeII", "CrII", "TiII", "FeIII"))
    # species of each upper / lower term, to predict fixed terms from the free terms of the same species
    up_sp = jnp.asarray(np.array([list(snames).index(u.split(":")[0]) for u in unames])); lo_sp = jnp.asarray(np.array([list(snames).index(u.split(":")[0]) for u in lnames]))
    def tied(th, mask, sp):
        ns = len(snames)
        mean_free = jax.ops.segment_sum(mask * th, sp, ns) / jnp.maximum(jax.ops.segment_sum(mask, sp, ns), 1.0)
        return mask * th + (1.0 - mask) * mean_free[sp]
    def metals_grid(p):
        th_up_eff, th_lo_eff = tied(p["th_up"], m_up, up_sp), tied(p["th_lo"], m_lo, lo_sp)
        dev = th_up_eff[uidx] + th_lo_eff[lidx] + fe_mask * m_mult[midx] * p["theta"][midx]
        inten = jnp.exp(p["log_sp"][sidx]) * base0 / norm_sj[sidx] * jnp.exp(dev)
        main = broaden(deposit(lw, inten * (1 - is_fe3), p["v_fe"]), jnp.exp(p["log_fwhm_fe"]))
        fe3 = broaden(deposit(lw, inten * is_fe3, p["v_fe3"]), jnp.exp(p["log_fwhm_fe3"]))
        return main + fe3
    fe0 = {"theta": jnp.zeros(len(mnames)), "th_up": jnp.zeros(len(unames)), "th_lo": jnp.zeros(len(lnames)), "log_sp": jnp.asarray(sp0),
           "log_fwhm_fe": jnp.log(1800.0), "v_fe": 0.0, "log_fwhm_fe3": jnp.log(1200.0), "v_fe3": 0.0}
    def metal_prior(p):
        r = 0.5 * jnp.sum((m_mult * p["theta"]) ** 2) + 0.5 * jnp.sum((m_up * p["th_up"] / 3.0) ** 2) + 0.5 * jnp.sum((m_lo * p["th_lo"] / 3.0) ** 2)
        # Cr II and Ti II minor relative to Fe II (ratio ~0.05, 1-sigma factor e); Fe III ratio ~0.03, wider
        if os.environ.get("NOSPPRIOR") == "1": return r + 0.5 * (p["v_fe"] / 1000) ** 2
        r += 0.5 * ((p["log_sp"][ICR] - p["log_sp"][IFE] - jnp.log(0.05)) / 1.0) ** 2 + 0.5 * ((p["log_sp"][ITI] - p["log_sp"][IFE] - jnp.log(0.05)) / 1.0) ** 2
        r += 0.5 * ((p["log_sp"][IFE3] - p["log_sp"][IFE] - jnp.log(0.03)) / 1.5) ** 2
        r += 0.5 * ((p["log_fwhm_fe"] - jnp.log(2000.0)) / float(os.environ.get("FE_FWHM_PRIOR", "0.5"))) ** 2  # Fe II width near the broad-line widths
        r += 0.5 * (p["v_fe"] / 1000) ** 2 + 0.5 * (p["v_fe3"] / 1500) ** 2 + 0.5 * ((p["log_fwhm_fe3"] - jnp.log(1200.0)) / 0.7) ** 2
        return r
else:
    uv = np.genfromtxt("/Users/colinburke/research/jaxqsofit/src/jaxqsofit/data/fe_uv.txt"); op = np.genfromtxt("/Users/colinburke/research/jaxqsofit/src/jaxqsofit/data/fe_optical.txt")
    twu, tfu = 10 ** uv[:, 0], np.maximum(uv[:, 1], 0); two, tfo = 10 ** op[:, 0], np.maximum(op[:, 1], 0)
    kk = (two > 3686) & (two < 7484)
    T = jnp.asarray(np.stack([np.interp(grid_np, twu, tfu / tfu.max(), left=0, right=0), np.interp(grid_np, two[kk], tfo[kk] / tfo[kk].max(), left=0, right=0)]))
    def metals_grid(p):
        shifted = jax.vmap(lambda t: jnp.interp(grid, grid * (1 + p["v_fe"] / C), t))(T)
        return broaden(jnp.exp(p["log_fe_parts"]) @ shifted, jnp.exp(p["log_fwhm_fe"]))
    fe0 = {"log_fe_parts": jnp.log(jnp.array([20.0, 20.0])), "log_fwhm_fe": jnp.log(1500.0), "v_fe": 0.0}
    def metal_prior(p): return 0.5 * (p["v_fe"] / 1000) ** 2

def components(p):
    fe = jnp.interp(w, grid, metals_grid(p))
    pl = jnp.exp(p["log_pl"]) * (w / 3000.0) ** p["alpha"]
    bc = jnp.exp(p["log_bc"]) * jnp.interp(w, grid, broaden(BC_GRID, jnp.exp(p["log_fwhm_b"][0])))
    mg = mgii_broad(p, w)
    other = 0.0
    for i, c0 in enumerate(BROAD.values()):
        for j in range(2):
            other = other + gauss(w, c0 * (1 + p["v_b"][j] / C), jnp.exp(p["log_fwhm_b"][j]), jnp.exp(p["log_fb"][i, j]))
    # high-order Balmer lines with the broad H-beta profile (both Gaussian components), case-B ratios x free factor
    ib = list(BROAD).index("Hb")
    for j in range(2):
        prof_w = jnp.exp(p["log_fb"][ib, j]) * jnp.exp(p["log_ho"])
        for lam_n, r_n in zip(HO_WAVE, HO_RATIO):
            bc = bc + gauss(w, lam_n * (1 + p["v_b"][j] / C), jnp.exp(p["log_fwhm_b"][j]), prof_w * r_n)
    names = list(NARROW)
    for i, (nm, c0) in enumerate(NARROW.items()):
        fl = jnp.exp(p["log_fn"][names.index("OIII5007")]) / 2.98 if nm == "OIII4959" else jnp.exp(p["log_fn"][i])
        g_ = gauss(w, c0 * (1 + p["v_n"] / C), jnp.exp(p["log_fwhm_n"]), fl)
        if nm == "MgII_na": mg = mg + g_
        else: other = other + g_
    return pl, bc, mg, other, fe
def model(p): return sum(components(p))

y_np, w_np = np.asarray(y), np.asarray(w)
p0 = {"log_pl": jnp.log(float(np.median(y_np[(w_np > 2950) & (w_np < 3050)]))), "alpha": -1.5, "log_bc": jnp.log(5.0),
      "v_b": jnp.array([0.0, 0.0]), "log_fwhm_b": jnp.log(jnp.array([2000.0, 6000.0])), "log_fb": jnp.full((len(BROAD), 2), jnp.log(300.0)),
      "mg_log_f": jnp.log(jnp.array([600.0, 300.0])), "mg_u_sig": jnp.array([-2.5, -1.0]), "mg_u_shift": jnp.zeros(2),
      "log_fn": jnp.full(len(NARROW), jnp.log(30.0)), "v_n": 0.0, "log_fwhm_n": jnp.log(500.0), "log_ho": 0.0, **fe0}
def loss(p):
    r = 0.5 * jnp.sum(((y - model(p)) / sig) ** 2) + metal_prior(p)
    r += 0.5 * ((p["log_fwhm_n"] - jnp.log(500.0)) / 0.7) ** 2 + 0.5 * (p["v_n"] / 300) ** 2
    r += 0.5 * (p["v_b"][0] / 1000) ** 2 + 0.5 * (p["v_b"][1] / 2000) ** 2
    r += 0.5 * ((p["log_fwhm_b"][0] - jnp.log(2000.0)) / 1.0) ** 2 + 0.5 * ((p["log_fwhm_b"][1] - jnp.log(6000.0)) / 0.7) ** 2
    r += 0.5 * (p["log_ho"] / 0.7) ** 2  # high-order Balmer series within ~factor e of case B
    r += 0.5 * jnp.sum(p["mg_u_shift"] ** 2) / 4.0 + 0.5 * jnp.sum(p["mg_u_sig"] ** 2) / 9.0  # weak, keeps the bounded transforms off their rails
    return r

adam = optax.adam(optax.cosine_decay_schedule(0.03, 3000, alpha=0.01))
@jax.jit
def adam_step(p, st):
    l, g = jax.value_and_grad(loss)(p); u, st = adam.update(g, st, p); return optax.apply_updates(p, u), st, l
lb = optax.lbfgs()
@jax.jit
def lb_step(p, st):
    l, g = jax.value_and_grad(loss)(p); u, st = lb.update(g, st, p, value=l, grad=g, value_fn=loss); return optax.apply_updates(p, u), st, l
p, st = p0, adam.init(p0)
for i in range(3000): p, st, l = adam_step(p, st)
st = lb.init(p)
for i in range(2000): p, st, l = lb_step(p, st)
pl, bc, mg, other, fe = components(p); mod = pl + bc + mg + other + fe
chi2 = float(jnp.sum(((y - mod) / sig) ** 2)); n = len(y)
# Mg II diagnostics on a fine grid: total flux and broad FWHM
wf = jnp.linspace(2650.0, 2950.0, 6001); mgb = np.asarray(mgii_broad(p, wf)); wf = np.asarray(wf)
above = wf[mgb >= 0.5 * mgb.max()]; mg_fwhm = (above.max() - above.min()) / MGII * C
mg_flux = float(np.trapezoid(mgb, wf))
fe_mg = float(np.trapezoid(np.interp(wf, np.asarray(grid), np.asarray(metals_grid(p))) * (np.abs(wf - MGII) < MGII * 4000 / C), wf))
print(f"{tag}: chi2/n {chi2/n:.3f} (chi2 {chi2:.0f}, n {n}) | Mg II broad flux {mg_flux:.0f}, FWHM {mg_fwhm:.0f} km/s | metal flux within +-4000 km/s of Mg II {fe_mg:.0f} | Fe FWHM {float(jnp.exp(p['log_fwhm_fe'])):.0f} km/s")
if mode == "line":
    print(f"  Fe III FWHM {float(jnp.exp(p['log_fwhm_fe3'])):.0f} km/s, shift {float(p['v_fe3']):.0f} km/s; species amplitudes / Fe II:",
          {sn: round(float(np.exp(p['log_sp'][i] - p['log_sp'][IFE])), 3) for i, sn in enumerate(snames)})
out = dict(w=w_np, y=y_np, sig=np.asarray(sig), model=np.asarray(mod), pl=np.asarray(pl), bc=np.asarray(bc), mg=np.asarray(mg), other=np.asarray(other),
           lines=np.asarray(mg + other), fe=np.asarray(fe), params={kk_: np.asarray(v) for kk_, v in p.items()}, chi2=chi2, n=n, z=s["z"],
           mg_flux=mg_flux, mg_fwhm=mg_fwhm, fe_under_mg=fe_mg)
pickle.dump(out, open(f"{D}/data/fit3_{tag}.pkl", "wb"))
