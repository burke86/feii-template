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

fit_opt.py: optical-only (3950-5900 A) single-stage fit, no line windows, to study the optical
Fe II residual structure. FIXW=<km/s> fixes the metal-line FWHM.

Usage: fit_opt.py <spectrum pickle name in data/> <line|bg92> <output tag>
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
LO, HI = float(os.environ.get("LO", "3950")), 5900.0
rw = s["wave"] / (1 + s["z"]); f = s["flux"] * (1 + s["z"]); iv = s["ivar"] / (1 + s["z"]) ** 2
EVAL_ONLY = os.environ.get("EVAL_ONLY")  # name of a saved fit: evaluate it on all pixels (Balmer edge included), no fitting
BALMER_FIT = os.environ.get("BALMER_FIT", "0") == "1"
m = (iv > 0) & (rw > LO) & (rw < HI) & (~((rw > 3550) & (rw < 3950)) | bool(EVAL_ONLY) | BALMER_FIT)  # Balmer edge not modeled
w, y, sig = rw[m], f[m], 1 / np.sqrt(iv[m])
if not s.get("synthetic", False):
    good = np.abs(y - median_filter(y, 31)) < 6 * sig
    w, y, sig = w[good], y[good], sig[good]
w, y, sig = jnp.asarray(w), jnp.asarray(y), jnp.asarray(sig)

DV = float(os.environ.get("DV", "10.0"))  # log-wavelength grid spacing (km/s)
grid_np = np.exp(np.arange(np.log(LO - 250), np.log(HI + 250), DV / C)); NG = len(grid_np); grid = jnp.asarray(grid_np)
NFFT = 1 << int(np.ceil(np.log2(NG + 2000))); vk = (jnp.fft.fftfreq(NFFT) * NFFT) * DV
FIXW = float(os.environ["FIXW"]) if "FIXW" in os.environ else None
ZONES = int(os.environ.get("ZONES", "1"))
BOUNDED = os.environ.get("BOUNDED", "0") == "1" or ZONES == 2  # smooth (sigmoid) width bounds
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
NARROW = {"MgII_na": MGII, "NeV": 3426.84, "OIII4363": 4364.44, "Hb_na": 4862.68, "OIII4959": 4960.30, "OIII5007": 5008.24, "FeVII": 5722.30}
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
MG_HBSHAPE = os.environ.get("MG_HBSHAPE", "0") == "1"  # broad Mg II takes the broad H-beta two-component profile
def mg_broad_flux(p):
    return jnp.exp(p["mg_log_ftot"]) if MG_HBSHAPE else jnp.sum(jnp.exp(p["mg_log_f"]))
def mgii_broad(p, wave):
    if MG_HBSHAPE:
        ib_ = list(BROAD).index("Hb"); fb_ = jnp.exp(p["log_fb"][ib_]); frac_ = fb_ / jnp.sum(fb_); s_ = jnp.exp(p["mg_log_scale"])
        return sum(gauss(wave, MGII * (1 + (p["v_b"][k] + p["v_mg"]) / C), jnp.exp(p["log_fwhm_b"][k]) * s_, jnp.exp(p["mg_log_ftot"]) * frac_[k]) for k in range(2))
    sig_ln = SIG_MIN + (SIG_MAX - SIG_MIN) * jax.nn.sigmoid(p["mg_u_sig"]); sh = SHIFT_MAX * jnp.tanh(p["mg_u_shift"])
    return sum(gauss_ln(wave, MGII, sig_ln[k], sh[k], jnp.exp(p["mg_log_f"][k])) for k in range(2))

# ---- primary-line windows (rest A) ------------------------------------------------------------
WINDOWS = [(MGII, 4000.0), (4862.68, 4000.0), (4341.68, 3000.0), (4102.89, 3000.0), (4687.02, 3000.0), (4960.30, 800.0), (5008.24, 800.0)]
def in_window(lam):
    out = np.zeros(len(lam), bool)
    for c0, dv in WINDOWS: out |= np.abs(lam - c0) < c0 * dv / C
    return out

# ---- Fe II and other metals -------------------------------------------------------------------
if mode == "line":
    files = ["lines_FeII_hot", "lines_TiII", "lines_CrII", "lines_FeIII"]
    parts = [np.load(f"{D}/data/{fn}.npz") for fn in files]; cat = lambda key: np.concatenate([P[key] for P in parts])
    lwave, lgf_np, mult_np, elo_np = cat("wave"), cat("loggf"), cat("mult"), cat("elo")
    k = (lwave > LO - 200) & (lwave < HI + 200); lwave, lgf_np, mult_np, elo_np = lwave[k], lgf_np[k], mult_np[k], elo_np[k]
    _spec_full = np.array([mm.split(":")[0] for mm in mult_np])
    FULL_NAMES = {"theta": np.unique(np.where(_spec_full == "FeII", mult_np, "other")), "th_up": np.unique([mm.split("-", 1)[1] for mm in mult_np]),
                  "th_lo": np.unique([mm.split("-")[0] for mm in mult_np])}
    FULL_NAMES["th_lo2"] = FULL_NAMES["th_lo"]
    LINE_KEYS_ALL = np.array([f"{w_:.3f}|{m_}" for w_, m_ in zip(lwave, mult_np)])
    if os.environ.get("PRUNE_KEEP"):  # keep only lines listed in the keep file (the lines carrying most of the metal flux)
        _keep = set(np.load(os.environ["PRUNE_KEEP"])["keys"].tolist()); km = np.array([kk_ in _keep for kk_ in LINE_KEYS_ALL])
        lwave, lgf_np, mult_np, elo_np, LINE_KEYS_ALL = lwave[km], lgf_np[km], mult_np[km], elo_np[km], LINE_KEYS_ALL[km]
        print(f"  pruned line list: {km.sum()} of {len(km)} lines kept")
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
    m_mult = np.ones_like(m_mult); m_mult[list(mnames).index("other")] = 0.0; m_up = np.ones_like(m_up); m_lo = np.ones_like(m_lo)  # no windows
    UNFIT_TIE = os.environ.get("UNFIT_TIE", "0") == "1"
    if UNFIT_TIE:  # tie parameters whose baseline flux lies mostly outside the fitted pixels (masked Balmer edge, outside LO-HI)
        fitted_line = (lwave > LO) & (lwave < HI) & (~((lwave > 3550) & (lwave < 3950)) | (os.environ.get("BALMER_FIT") == "1"))
        def fit_frac_mask(idx, n, restrict=None):
            r_ = 1.0 if restrict is None else restrict
            tot = np.bincount(idx, bl * r_, minlength=n); inn = np.bincount(idx, bl * fitted_line * r_, minlength=n)
            return (np.where(tot > 0, inn / np.maximum(tot, 1e-300), 0.0) >= 0.5).astype(float)
        m_mult = fit_frac_mask(midx_np, len(mnames), is_fe.astype(float)); m_mult[list(mnames).index("other")] = 0.0
        m_up = fit_frac_mask(uidx_np, len(unames)); m_lo = fit_frac_mask(lidx_np, len(lnames))
        print(f"  tied (mostly unfitted): {int((m_mult == 0).sum()) - 1}/{len(mnames) - 1} Fe II multiplets, {int((m_up == 0).sum())}/{len(unames)} upper terms, {int((m_lo == 0).sum())}/{len(lnames)} lower terms")
    if os.environ.get("NOFIX") == "1":
        m_mult = np.ones_like(m_mult); m_mult[list(mnames).index("other")] = 0.0; m_up = np.ones_like(m_up); m_lo = np.ones_like(m_lo)
    print(f"{len(lwave)} lines; species {list(snames)}; fixed (>50% of flux under primary lines): "
          f"{int((m_mult == 0).sum()) - 1}/{len(mnames) - 1} Fe II multiplets, {int((m_up == 0).sum())}/{len(unames)} upper terms, {int((m_lo == 0).sum())}/{len(lnames)} lower terms")
    print("  fraction of baseline metal flux inside the windows: %.3f" % (np.sum(bl * inw) / np.sum(bl)))
    lw, base0, lidx, uidx, midx, sidx = (jnp.asarray(a) for a in (lwave, base0_np, lidx_np, uidx_np, midx_np, sidx_np))
    FILT = {"v": jnp.ones(len(lwave))}  # per-line multiplier, used to render one species at a time
    norm_sj = jnp.asarray(norm_s); fe_mask = jnp.asarray(is_fe.astype(float)); m_mult, m_up, m_lo = map(jnp.asarray, (m_mult, m_up, m_lo))
    is_fe3 = jnp.asarray((spec_np == "FeIII").astype(float))
    is_opt = jnp.asarray((lwave > 3500).astype(float)); FIXW_OPT = float(os.environ["FIXW_OPT"]) if "FIXW_OPT" in os.environ else None
    IFE, ICR, ITI, IFE3 = (list(snames).index(x) for x in ("FeII", "CrII", "TiII", "FeIII"))
    MINOR_CAP = float(os.environ.get("MINOR_CAP", "0"))  # if > 0: Ti II and Cr II amplitudes <= MINOR_CAP x Fe II (smooth bound)
    is_minor_s = jnp.asarray([1.0 if s_ in ("TiII", "CrII") else 0.0 for s_ in snames])
    def sp_amp(p):
        a = jnp.exp(p["log_sp"])
        if MINOR_CAP > 0:
            capped = a[IFE] * MINOR_CAP * jax.nn.sigmoid(p["log_sp"] - p["log_sp"][IFE] - jnp.log(0.5 * MINOR_CAP))
            a = jnp.where(is_minor_s > 0, capped, a)
        return a
    # species of each upper / lower term, to predict fixed terms from the free terms of the same species
    up_sp = jnp.asarray(np.array([list(snames).index(u.split(":")[0]) for u in unames])); lo_sp = jnp.asarray(np.array([list(snames).index(u.split(":")[0]) for u in lnames]))
    # term prior widths: N(0, 3) for Fe II and Fe III, N(0, TERM_SIG_MINOR) for Ti II and Cr II
    _minor = {"TiII", "CrII"}; _tsm = float(os.environ.get("TERM_SIG_MINOR", "3.0"))
    sig_up = jnp.asarray([_tsm if u.split(":")[0] in _minor else 3.0 for u in unames]); sig_lo = jnp.asarray([_tsm if u.split(":")[0] in _minor else 3.0 for u in lnames])
    MGWIN = os.environ.get("MGWIN", "0") == "1"
    _win_centers = [2798.75]
    if os.environ.get("LINEWIN", "0") == "1":  # same rule under every strong broad line
        MGWIN = True; _win_centers += [4862.68, 4341.68, 4102.89, 4687.02]
    in_mgwin = jnp.asarray(np.any([np.abs(lwave - c_) < c_ * 5000.0 / C for c_ in _win_centers], axis=0).astype(float))  # lines within +-5000 km/s
    in_mg_only = jnp.asarray((np.abs(lwave - 2798.75) < 2798.75 * 5000.0 / C).astype(float))
    FE_MGWIN = 1.0 if os.environ.get("FE_MGWIN", "0") == "1" else 0.0  # Fe II under Mg II also follows species-mean terms
    def species_mean(th, sp):
        ns = len(snames)
        return jax.ops.segment_sum(th, sp, ns) / jnp.maximum(jax.ops.segment_sum(jnp.ones_like(th), sp, ns), 1.0)
    def tied(th, mask, sp):
        ns = len(snames)
        mean_free = jax.ops.segment_sum(mask * th, sp, ns) / jnp.maximum(jax.ops.segment_sum(mask, sp, ns), 1.0)
        return mask * th + (1.0 - mask) * mean_free[sp]
    ESCAPE = os.environ.get("ESCAPE", "0") == "1"
    gf_lam = jnp.asarray(10 ** lgf_np * (lwave / 4500.0))
    def escape_beta(tau):
        tau = jnp.maximum(tau, 1e-8)
        return jnp.where(tau < 1e-3, 1.0 - 0.5 * tau, -jnp.expm1(-tau) / tau)
    def fwhm_main(p): return 5000.0 * jax.nn.sigmoid(p["log_fwhm_fe"] - jnp.log(2500.0)) if ESCAPE else jnp.exp(p["log_fwhm_fe"])
    def fwhm_fe3(p): return 300.0 + 3700.0 * jax.nn.sigmoid(p["log_fwhm_fe3"] - jnp.log(1200.0)) if (ESCAPE or os.environ.get("EWIDTH") == "1" or os.environ.get("TWIDTH") == "1" or os.environ.get("ZONES") == "2" or os.environ.get("BOUNDED") == "1") else jnp.exp(p["log_fwhm_fe3"])
    EWIDTH = os.environ.get("EWIDTH", "0") == "1"
    E_EDGES = np.array([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 20.0])
    ebin_np = np.clip(np.digitize(elo_np, E_EDGES) - 1, 0, len(E_EDGES) - 2)
    e_center = np.array([elo_np[ebin_np == b].mean() if np.any(ebin_np == b) else 0.5 * (E_EDGES[b] + E_EDGES[b + 1]) for b in range(len(E_EDGES) - 1)])
    ebin_masks = [jnp.asarray((ebin_np == b).astype(float)) for b in range(len(E_EDGES) - 1)]
    def ewidths(p): return jnp.clip(jnp.exp(p["ew_a"] + p["ew_b"] * (jnp.asarray(e_center) - 2.0)), 300.0, 5000.0)
    TWIDTH = os.environ.get("TWIDTH", "0") == "1"
    ZONES = int(os.environ.get("ZONES", "1"))
    def zone_widths(p):
        fw1 = 300.0 + 4700.0 * jax.nn.sigmoid(p["u_fw1"])
        return fw1, fw1 + jnp.maximum(4000.0 - fw1, 1.0) * jax.nn.sigmoid(p["u_fw2"])
    WGRID = np.geomspace(400.0, 5000.0, 10); LWG = jnp.log(jnp.asarray(WGRID))
    lgf_lam = jnp.asarray(lgf_np + np.log10(lwave / 4500.0)); elo_j = jnp.asarray(elo_np)
    def line_widths(p):  # FWHM from an optical-depth proxy: tau ~ gf * lambda * exp(-E_low / kT)
        log10_tau = lgf_lam - elo_j / jnp.exp(p["log_kTlo"]) / jnp.log(10.0)
        return jnp.clip(jnp.exp(p["tw_a"] + p["tw_b"] * log10_tau), WGRID[0], WGRID[-1]), log10_tau
    def inten_dbg(p):
        th_up_eff, th_lo_eff = tied(p["th_up"], m_up, up_sp), tied(p["th_lo"], m_lo, lo_sp)
        return sp_amp(p)[sidx] * base0 * FILT['v'] / norm_sj[sidx] * jnp.exp(th_up_eff[uidx] + th_lo_eff[lidx] + fe_mask * m_mult[midx] * p["theta"][midx])
    MINOR_FLUX_CAP = float(os.environ.get("MINOR_FLUX_CAP", "0"))  # Ti II, Cr II rendered flux <= cap x Fe II (2250-5850 A)
    in_fit_range = jnp.asarray(((lwave > 2250) & (lwave < 5850)).astype(float))
    def minor_flux_cap(inten):
        if MINOR_FLUX_CAP <= 0: return inten
        f_fe = jnp.sum(inten * fe_mask * in_fit_range)
        out_ = inten
        for s_ in ("TiII", "CrII"):
            ms_ = jnp.asarray((spec_np == s_).astype(float)); ratio = jnp.sum(inten * ms_ * in_fit_range) / jnp.maximum(f_fe, 1e-300)
            fac = (1.0 + (ratio / MINOR_FLUX_CAP) ** 4) ** -0.25  # about 1 well below the cap, about cap/ratio above it
            out_ = out_ * (1.0 - ms_ + ms_ * fac)
        return out_
    TEMPLATE = os.environ.get("TEMPLATE")  # npz with line_keys and H (K x lines): template-mode fit
    if TEMPLATE:
        _tz = np.load(TEMPLATE, allow_pickle=True); _pos = {k_: i_ for i_, k_ in enumerate(_tz["line_keys"])}
        TMPL_H = jnp.asarray(np.stack([[_tz["H"][k_][_pos[kk_]] if kk_ in _pos else 0.0 for kk_ in LINE_KEYS_ALL] for k_ in range(_tz["H"].shape[0])]))
        print(f"  template mode: K = {TMPL_H.shape[0]} components from {TEMPLATE}")
    def inten_render(p):  # per-line intensities exactly as rendered by the one-zone model (window rules applied)
        if TEMPLATE: return (jnp.exp(p["log_tmpl"]) @ TMPL_H) * FILT['v']
        th_up_eff, th_lo_eff = tied(p["th_up"], m_up, up_sp), tied(p["th_lo"], m_lo, lo_sp)
        up_l, lo_l, th_m = th_up_eff[uidx], th_lo_eff[lidx], fe_mask * m_mult[midx] * p["theta"][midx]
        if MGWIN:
            pred = in_mgwin * (1.0 - fe_mask) + FE_MGWIN * in_mg_only * fe_mask
            up_l = (1 - pred) * up_l + pred * species_mean(th_up_eff, up_sp)[sidx]
            lo_l = (1 - pred) * lo_l + pred * species_mean(th_lo_eff, lo_sp)[sidx]
            th_m = th_m * (1 - in_mgwin)
        return minor_flux_cap(sp_amp(p)[sidx] * base0 / norm_sj[sidx] * jnp.exp(up_l + lo_l + th_m)) * FILT['v']
    def metals_grid(p):
        if TEMPLATE:
            return broaden(deposit(lw, inten_render(p), p["v_fe"]), 300.0 + 4700.0 * jax.nn.sigmoid(p["u_fw1"]))
        th_up_eff, th_lo_eff = tied(p["th_up"], m_up, up_sp), tied(p["th_lo"], m_lo, lo_sp)
        if ESCAPE:
            # Sobolev escape: I = A_s * P_up * gf / lambda^3 * beta(tau), tau = tau0_s * gf * lambda * P_low
            dev = th_up_eff[uidx] + fe_mask * m_mult[midx] * p["theta"][midx]
            tau = jnp.exp(p["log_tau0"][sidx] + th_lo_eff[lidx]) * gf_lam
            inten = sp_amp(p)[sidx] * base0 * FILT['v'] / norm_sj[sidx] * jnp.exp(dev) * escape_beta(tau)
        else:
            up_l, lo_l, th_m = th_up_eff[uidx], th_lo_eff[lidx], fe_mask * m_mult[midx] * p["theta"][midx]
            if MGWIN:  # same rule as the two-zone path: under Mg II, minor species use species-mean terms, Fe II no multiplet deviation
                pred = in_mgwin * (1.0 - fe_mask) + FE_MGWIN * in_mg_only * fe_mask
                up_l = (1 - pred) * up_l + pred * species_mean(th_up_eff, up_sp)[sidx]
                lo_l = (1 - pred) * lo_l + pred * species_mean(th_lo_eff, lo_sp)[sidx]
                th_m = th_m * (1 - in_mgwin)
            inten = minor_flux_cap(sp_amp(p)[sidx] * base0 / norm_sj[sidx] * jnp.exp(up_l + lo_l + th_m)) * FILT['v']
        if FIXW_OPT:  # optical lines (> 3500 A): own shift, width fixed from the optical-only fit; UV lines: free width
            main = broaden(deposit(lw, inten * (1 - is_fe3) * (1 - is_opt), p["v_fe"]), jnp.exp(p["log_fwhm_fe"])) \
                + broaden(deposit(lw, inten * (1 - is_fe3) * is_opt, p["v_fe_opt"]), FIXW_OPT)
        else:
            main = broaden(deposit(lw, inten * (1 - is_fe3), p["v_fe"]), FIXW if FIXW else (300.0 + 4700.0 * jax.nn.sigmoid(p["u_fw1"]) if BOUNDED else fwhm_main(p)))
        if ZONES == 2:  # two kinematic zones; zone-specific lower-term escape factors and amplitude, shared upper terms
            th_lo2_eff = tied(p["th_lo2"], m_lo, lo_sp)
            up_l, lo_l, lo2_l, th_m = th_up_eff[uidx], th_lo_eff[lidx], th_lo2_eff[lidx], fe_mask * m_mult[midx] * p["theta"][midx]
            if MGWIN:  # under Mg II: minor species follow their species-mean terms; Fe II keeps its terms but no multiplet deviation
                pred = in_mgwin * (1.0 - fe_mask) + FE_MGWIN * in_mg_only * fe_mask
                up_l = (1 - pred) * up_l + pred * species_mean(th_up_eff, up_sp)[sidx]
                lo_l = (1 - pred) * lo_l + pred * species_mean(th_lo_eff, lo_sp)[sidx]
                lo2_l = (1 - pred) * lo2_l + pred * species_mean(th_lo2_eff, lo_sp)[sidx]
                th_m = th_m * (1 - in_mgwin)
            base_z = sp_amp(p)[sidx] * base0 * FILT['v'] / norm_sj[sidx] * jnp.exp(up_l + th_m) * (1 - is_fe3)
            fw1, fw2 = zone_widths(p)
            main = broaden(deposit(lw, base_z * jnp.exp(lo_l), p["v_fe"]), fw1) \
                + broaden(deposit(lw, base_z * jnp.exp(p["log_zamp2"] + lo2_l), p["v_fe_z2"]), fw2)
        if TWIDTH:  # width varies smoothly with line optical depth; split each line between the two nearest preset widths
            fw, _ = line_widths(p)
            x = (jnp.log(fw) - LWG[0]) / (LWG[1] - LWG[0]); i0 = jnp.clip(jnp.floor(x).astype(int), 0, len(WGRID) - 2); fr = jnp.clip(x - i0, 0.0, 1.0)
            main = 0.0
            for b in range(len(WGRID)):
                wt_b = jnp.where(i0 == b, 1 - fr, 0.0) + jnp.where(i0 + 1 == b, fr, 0.0)
                main = main + broaden(deposit(lw, inten * (1 - is_fe3) * wt_b, p["v_fe"]), WGRID[b])
        if EWIDTH:  # width varies smoothly with lower-level energy
            fw = ewidths(p)
            main = sum(broaden(deposit(lw, inten * (1 - is_fe3) * mb, p["v_fe"]), fw[b]) for b, mb in enumerate(ebin_masks))
        fe3 = broaden(deposit(lw, inten * is_fe3, p["v_fe3"]), fwhm_fe3(p))
        return main + fe3
    fe0 = {"theta": jnp.zeros(len(mnames)), "th_up": jnp.zeros(len(unames)), "th_lo": jnp.zeros(len(lnames)), "log_sp": jnp.asarray(sp0),
           "log_fwhm_fe": jnp.log(1800.0), "v_fe": 0.0, "log_fwhm_fe3": jnp.log(1200.0), "v_fe3": 0.0,
           "log_tau0": jnp.full(len(snames), jnp.log(10.0)), "ew_a": jnp.log(2000.0), "ew_b": 0.0, "tw_a": jnp.log(2000.0), "tw_b": 0.0, "log_kTlo": jnp.log(1.0),
           "th_lo2": jnp.zeros(len(lnames)), "log_zamp2": jnp.log(0.3), "log_dfwhm_z2": jnp.log(1500.0), "v_fe_z2": 0.0,
           "u_fw1": 0.0, "u_fw2": 0.0}
    if os.environ.get("ZONES") == "2": fe0["log_fwhm_fe"] = jnp.log(1400.0)
    if FIXW_OPT: fe0 = {**fe0, "v_fe_opt": 0.0}
    def metal_prior(p):
        r = 0.5 * jnp.sum((m_mult * p["theta"]) ** 2) + 0.5 * jnp.sum((m_up * p["th_up"] / sig_up) ** 2) + 0.5 * jnp.sum((m_lo * p["th_lo"] / sig_lo) ** 2)
        # Cr II and Ti II minor relative to Fe II (ratio ~0.05, 1-sigma factor e); Fe III ratio ~0.03, wider
        if os.environ.get("NOSPPRIOR") == "1": return r + 0.5 * (p["v_fe"] / 1000) ** 2
        r += 0.5 * ((p["log_sp"][ICR] - p["log_sp"][IFE] - jnp.log(0.05)) / 1.0) ** 2 + 0.5 * ((p["log_sp"][ITI] - p["log_sp"][IFE] - jnp.log(0.05)) / 1.0) ** 2
        r += 0.5 * ((p["log_sp"][IFE3] - p["log_sp"][IFE] - jnp.log(0.03)) / 1.5) ** 2
        r += 0.5 * ((p["log_fwhm_fe"] - jnp.log(2000.0)) / float(os.environ.get("FE_FWHM_PRIOR", "0.5" if ZONES == 1 else "1.5"))) ** 2  # Fe II width near the broad-line widths
        if FIXW_OPT: r += 0.5 * (p["v_fe_opt"] / 1000) ** 2
        r += 0.5 * (p["v_fe"] / 1000) ** 2 + 0.5 * (p["v_fe3"] / 1500) ** 2 + 0.5 * ((p["log_fwhm_fe3"] - jnp.log(1200.0)) / 0.7) ** 2
        r += 0.5 * jnp.sum(((p["log_tau0"] - jnp.log(10.0)) / 4.0) ** 2)
        if ZONES == 2:
            r += 0.5 * jnp.sum((m_lo * p["th_lo2"] / 3.0) ** 2) + 0.5 * ((p["log_zamp2"] - jnp.log(0.3)) / 2.0) ** 2 + 0.5 * (p["v_fe_z2"] / 1500) ** 2
        if TWIDTH: r += 0.5 * ((p["tw_a"] - jnp.log(2000.0)) / 0.7) ** 2 + 0.5 * (p["tw_b"] / 0.5) ** 2 + 0.5 * (p["log_kTlo"] / 1.0) ** 2
        if EWIDTH: r += 0.5 * ((p["ew_a"] - jnp.log(2000.0)) / 0.7) ** 2 + 0.5 * (p["ew_b"] / 0.5) ** 2
        return r
else:
    uv = np.genfromtxt("/Users/colinburke/research/jaxqsofit/src/jaxqsofit/data/fe_uv.txt"); op = np.genfromtxt("/Users/colinburke/research/jaxqsofit/src/jaxqsofit/data/fe_optical.txt")
    twu, tfu = 10 ** uv[:, 0], np.maximum(uv[:, 1], 0); two, tfo = 10 ** op[:, 0], np.maximum(op[:, 1], 0)
    kk = (two > 3686) & (two < 7484)
    T = jnp.asarray(np.stack([np.interp(grid_np, twu, tfu / tfu.max(), left=0, right=0), np.interp(grid_np, two[kk], tfo[kk] / tfo[kk].max(), left=0, right=0)]))
    def metals_grid(p):
        shifted = jax.vmap(lambda t: jnp.interp(grid, grid * (1 + p["v_fe"] / C), t))(T)
        return broaden(jnp.exp(p["log_fe_parts"]) @ shifted, jnp.exp(p["log_fwhm_fe"]))  # BG92: extra broadening on the I Zw 1 template
    fe0 = {"log_fe_parts": jnp.log(jnp.array([20.0, 20.0])), "log_fwhm_fe": jnp.log(1500.0), "v_fe": 0.0}
    def metal_prior(p): return 0.5 * (p["v_fe"] / 1000) ** 2

MGNA_CAP = float(os.environ.get("MGNA_CAP", "0"))
RH = 109677.58
N_HO = np.arange(7, 51); HO_WAVE = 1e8 / (RH * (0.25 - 1.0 / N_HO ** 2))
HO_RATIO = np.array([{7: 0.159, 8: 0.105, 9: 0.0731, 10: 0.0530}.get(int(n_), 0.0530 * (10.0 / n_) ** 3) for n_ in N_HO])  # case B / H-beta
HO_WAVE_J, HO_RATIO_J = jnp.asarray(HO_WAVE), jnp.asarray(HO_RATIO)
NARROW_EXTRA = {"OII3728": 3728.48, "NeIII3869": 3869.86, "NeIII3968": 3968.59}
def components(p):
    fe = jnp.interp(w, grid, metals_grid(p))
    pl = jnp.exp(p["log_pl"]) * (w / 3000.0) ** p["alpha"]
    bc = jnp.exp(p["log_bc"]) * jnp.interp(w, grid, broaden(BC_GRID, jnp.exp(p["log_fwhm_b"][0])))
    mg = mgii_broad(p, w)
    other = 0.0
    for i, c0 in enumerate(BROAD.values()):
        for j in range(2):
            other = other + gauss(w, c0 * (1 + p["v_b"][j] / C), jnp.exp(p["log_fwhm_b"][j]), jnp.exp(p["log_fb"][i, j]))
    if BALMER_FIT:  # high-order Balmer series with the broad H-beta profile, case-B ratios x one free factor; extra narrow lines
        ib = list(BROAD).index("Hb")
        for j in range(2):  # render the series on the common grid and broaden with one FFT per H-beta component
            g_ho = deposit(HO_WAVE_J, HO_RATIO_J * jnp.exp(p["log_fb"][ib, j] + p["log_ho"]), p["v_b"][j])
            bc = bc + jnp.interp(w, grid, broaden(g_ho, jnp.exp(p["log_fwhm_b"][j])))
        for i, c0 in enumerate(NARROW_EXTRA.values()):
            other = other + gauss(w, c0 * (1 + p["v_n"] / C), jnp.exp(p["log_fwhm_n"]), jnp.exp(p["log_fn_extra"][i]))
    names = list(NARROW)
    for i, (nm, c0) in enumerate(NARROW.items()):
        fl = jnp.exp(p["log_fn"][names.index("OIII5007")]) / 2.98 if nm == "OIII4959" else jnp.exp(p["log_fn"][i])
        if nm == "MgII_na" and MGNA_CAP > 0:  # narrow Mg II <= MGNA_CAP x broad Mg II flux
            f_br = mg_broad_flux(p); fl = MGNA_CAP * f_br * jax.nn.sigmoid(p["log_fn"][i] - jnp.log(0.5 * MGNA_CAP * f_br))
        g_ = gauss(w, c0 * (1 + p["v_n"] / C), jnp.exp(p["log_fwhm_n"]), fl)
        if nm == "MgII_na": mg = mg + g_
        else: other = other + g_
    return pl, bc, mg, other, fe
def model(p): return sum(components(p))

y_np, w_np = np.asarray(y), np.asarray(w)
p0 = {"log_pl": jnp.log(float(np.median(y_np[(w_np > 5050) & (w_np < 5150)]) * (3000.0 / 5100.0) ** -1.5)), "alpha": -1.5, "log_bc": jnp.log(5.0),
      "v_b": jnp.array([0.0, 0.0]), "log_fwhm_b": jnp.log(jnp.array([2000.0, 6000.0])), "log_fb": jnp.full((len(BROAD), 2), jnp.log(300.0)),
      "mg_log_f": jnp.log(jnp.array([600.0, 300.0])), "mg_u_sig": jnp.array([-2.5, -1.0]), "mg_u_shift": jnp.zeros(2),
      "log_fn": jnp.full(len(NARROW), jnp.log(30.0)), "v_n": 0.0, "log_fwhm_n": jnp.log(500.0), **fe0}
CONT_FROM = os.environ.get("CONT_FROM")  # fix power law and Balmer continuum at another fit's values
CONT_KEYS = ("log_pl", "alpha", "log_bc")
if CONT_FROM:
    _cf = pickle.load(open(f"{D}/data/fitopt_{CONT_FROM}.pkl", "rb"))["params"]
    CONT_FIXED = {k_: jnp.asarray(_cf[k_]) for k_ in CONT_KEYS}
    print("continuum fixed from", CONT_FROM, {k_: float(v) for k_, v in CONT_FIXED.items()})
p0["log_ho"] = jnp.asarray(0.0); p0["log_fn_extra"] = jnp.full(3, jnp.log(10.0))
p0["mg_log_ftot"] = jnp.log(900.0); p0["mg_log_scale"] = jnp.asarray(0.0); p0["v_mg"] = jnp.asarray(0.0)
if mode == "line" and TEMPLATE: p0["log_tmpl"] = jnp.full(TMPL_H.shape[0], jnp.log(float(os.environ.get("TMPL_INIT", "3000")) / TMPL_H.shape[0]))
SP_ANCHOR = None  # set after the warm start when SP_ANCHOR=1
MGHB_PRIOR = os.environ.get("MGHB_PRIOR", "0") == "1"
HGHB_PRIOR = os.environ.get("HGHB_PRIOR", "0") == "1"
def _moment_fwhm(f, mu, sd):
    f = f / jnp.sum(f); m = jnp.sum(f * mu)
    return 2.3548 * jnp.sqrt(jnp.sum(f * (sd ** 2 + mu ** 2)) - m ** 2)
def mg_fwhm_eff(p):  # km/s
    sig_ln = SIG_MIN + (SIG_MAX - SIG_MIN) * jax.nn.sigmoid(p["mg_u_sig"]); sh = SHIFT_MAX * jnp.tanh(p["mg_u_shift"])
    return _moment_fwhm(jnp.exp(p["mg_log_f"]), sh * C, sig_ln * C)
def hb_fwhm_eff(p):
    ib_ = list(BROAD).index("Hb")
    return _moment_fwhm(jnp.exp(p["log_fb"][ib_]), p["v_b"], jnp.exp(p["log_fwhm_b"]) / 2.3548)
SLOPE_PRIOR = os.environ.get("SLOPE_PRIOR", "0") == "1"
MASKLINES = os.environ.get("MASKLINES", "0") == "1"
WT = jnp.asarray((~in_window(np.asarray(w))).astype(float)) if MASKLINES else 1.0  # strong emission-line regions get zero weight
def loss(p):
    if CONT_FROM: p = {**p, **CONT_FIXED}
    r = 0.5 * jnp.sum(WT * ((y - model(p)) / sig) ** 2) + metal_prior(p)
    if SLOPE_PRIOR: r += 0.5 * ((p["alpha"] + 1.5) / 0.5) ** 2
    if BALMER_FIT: r += 0.5 * (p["log_ho"] / 0.7) ** 2
    if SP_ANCHOR is not None: r += 0.5 * jnp.sum(((p["log_sp"] - SP_ANCHOR) / 3.0) ** 2)  # keep species amplitudes out of the zero-gradient region
    if MGHB_PRIOR and not MG_HBSHAPE: r += 0.5 * ((jnp.log(mg_fwhm_eff(p)) - jnp.log(hb_fwhm_eff(p))) / 0.3) ** 2
    if MG_HBSHAPE: r += 0.5 * (p["mg_log_scale"] / 0.25) ** 2 + 0.5 * (p["v_mg"] / 1000.0) ** 2
    if HGHB_PRIOR:  # broad H-gamma / H-beta flux ratio ~ 0.35 within a factor of about 1.5
        _ib, _ig = list(BROAD).index("Hb"), list(BROAD).index("Hg")
        r += 0.5 * ((jnp.log(jnp.sum(jnp.exp(p["log_fb"][_ig])) / jnp.sum(jnp.exp(p["log_fb"][_ib]))) - jnp.log(0.35)) / 0.405) ** 2  # typical quasar power-law slope (f_lambda)
    r += 0.5 * ((p["log_fwhm_n"] - jnp.log(500.0)) / 0.7) ** 2 + 0.5 * (p["v_n"] / 300) ** 2
    r += 0.5 * (p["v_b"][0] / 1000) ** 2 + 0.5 * (p["v_b"][1] / 2000) ** 2
    r += 0.5 * ((p["log_fwhm_b"][0] - jnp.log(2000.0)) / 1.0) ** 2 + 0.5 * ((p["log_fwhm_b"][1] - jnp.log(6000.0)) / 0.7) ** 2
    r += 0.5 * jnp.sum(p["mg_u_shift"] ** 2) / 4.0 + 0.5 * jnp.sum(p["mg_u_sig"] ** 2) / 9.0  # weak, keeps the bounded transforms off their rails
    return r

def optimize(p_all, free_keys=None, n_adam=3000, n_lbfgs=2000, lr=0.03):
    free_keys = list(p_all) if free_keys is None else list(free_keys)
    fixed = {k_: v for k_, v in p_all.items() if k_ not in free_keys}
    q0 = {k_: p_all[k_] for k_ in free_keys}
    lf = lambda q: loss({**fixed, **q})
    adam = optax.adam(optax.cosine_decay_schedule(lr, max(n_adam, 1), alpha=0.01))
    @jax.jit
    def adam_step(q, st):
        l, g = jax.value_and_grad(lf)(q); u, st = adam.update(g, st, q); return optax.apply_updates(q, u), st, l
    lb = optax.lbfgs()
    @jax.jit
    def lb_step(q, st):
        l, g = jax.value_and_grad(lf)(q); u, st = lb.update(g, st, q, value=l, grad=g, value_fn=lf); return optax.apply_updates(q, u), st, l
    q, st = q0, adam.init(q0)
    for _ in range(n_adam): q, st, _l = adam_step(q, st)
    st = lb.init(q)
    for _ in range(n_lbfgs): q, st, _l = lb_step(q, st)
    l, g = jax.value_and_grad(lf)(q)
    gn = float(jnp.sqrt(sum(jnp.sum(jnp.asarray(v) ** 2) for v in jax.tree_util.tree_leaves(g))))
    print(f"  optimize ({len(free_keys)} parameter groups): final loss {float(l):.1f}, gradient norm {gn:.3g}", flush=True)
    return {**fixed, **q}

def _remap_terms(src):
    if mode != "line": return src
    cur = {"theta": mnames, "th_up": unames, "th_lo": lnames, "th_lo2": lnames}
    out_ = dict(src)
    for key_, names_ in cur.items():
        if key_ in src and np.shape(src[key_])[0] == len(FULL_NAMES[key_]) and len(FULL_NAMES[key_]) != len(names_):
            pos = {n_: i_ for i_, n_ in enumerate(FULL_NAMES[key_])}
            out_[key_] = np.asarray([src[key_][pos[n_]] if n_ in pos else 0.0 for n_ in names_])
    return out_
INIT_FROM = os.environ.get("INIT_FROM")
if EVAL_ONLY:
    _src_eval = pickle.load(open(f"{D}/data/fitopt_{EVAL_ONLY}.pkl", "rb")); _ep = _remap_terms(_src_eval["params"])
    if mode == "line" and "masks" in _src_eval and len(_src_eval["masks"]["m_mult"]) == len(mnames):  # reproduce the fit's tying
        m_mult, m_up, m_lo = (jnp.asarray(_src_eval["masks"][k_]) for k_ in ("m_mult", "m_up", "m_lo"))
    for k_, v in _ep.items():
        if k_ in p0 and np.shape(p0[k_]) == np.shape(v): p0[k_] = jnp.asarray(v)
    INIT_FROM = None
if INIT_FROM:
    _ip = _remap_terms(pickle.load(open(f"{D}/data/fitopt_{INIT_FROM}.pkl", "rb"))["params"])
    for k_, v in _ip.items():
        if k_ in p0 and np.shape(p0[k_]) == np.shape(v): p0[k_] = jnp.asarray(v)
    if os.environ.get("RESET_LINE_AMPS", "0") == "1":  # line fluxes are object-specific: never inherit (a tiny inherited log flux has no gradient)
        for k_ in ("log_fb", "log_fn", "log_fn_extra", "mg_log_f", "mg_log_ftot"):
            p0[k_] = jnp.maximum(jnp.asarray(p0[k_]), jnp.log(30.0)) if k_ != "log_fn_extra" else jnp.full(np.shape(p0[k_]), jnp.log(30.0))
    if BOUNDED and os.environ.get("SRC_BOUNDED", "0") != "1":
        fw1_0 = float(np.clip(np.exp(_ip["log_fwhm_fe"]), 400, 4500))
        p0["u_fw1"] = jnp.log((fw1_0 - 300) / 4700) - jnp.log(1 - (fw1_0 - 300) / 4700)
        p0["log_fwhm_fe3"] = jnp.log(1200.0)  # the old Fe III width ran away (about 41,500 km/s); restart it inside the bounds
    if ZONES == 2 and os.environ.get("SRC_ZONES2", "0") != "1":  # embed the one-zone solution: zone 1 = one-zone fit, zone 2 weak and moderately broader
        fw1_0 = float(np.clip(np.exp(_ip["log_fwhm_fe"]), 400, 4500)); fw2_0 = min(fw1_0 + 1200.0, 3900.0)
        p0["u_fw1"] = jnp.log((fw1_0 - 300) / 4700) - jnp.log(1 - (fw1_0 - 300) / 4700)
        _x = (fw2_0 - fw1_0) / (4000.0 - fw1_0); p0["u_fw2"] = jnp.log(_x) - jnp.log(1 - _x)
        p0["th_lo2"] = jnp.asarray(_ip["th_lo"]); p0["v_fe_z2"] = jnp.asarray(_ip["v_fe"]); p0["log_zamp2"] = jnp.log(0.01)
    _pc = {**p0, **CONT_FIXED} if CONT_FROM else p0
    print(f"warm start from {INIT_FROM}: initial loss {float(loss(p0)):.1f}, initial chi2 {float(jnp.sum(((y - model(_pc)) / sig) ** 2)):.0f}")
    _ref = pickle.load(open(f"{D}/data/fitopt_{INIT_FROM}.pkl", "rb"))
    print(f"  (reference fit {INIT_FROM}: chi2 {_ref['chi2']:.0f})")
SP_ANCHOR = jnp.asarray(p0["log_sp"]) if (mode == "line" and os.environ.get("SP_ANCHOR") == "1") else None
if mode == "line" and os.environ.get("FAST_PARAMS") == "1" and INIT_FROM:
    _fl = np.asarray(inten_dbg(p0)); _thr = float(os.environ.get("FAST_THR", "1e-3"))
    _fe = is_fe & (_fl > 0)
    _msh = np.bincount(midx_np, _fl * is_fe, minlength=len(mnames)) / max(_fl[_fe].sum(), 1e-300)
    _sp_tot = np.bincount(sidx_np, _fl, minlength=len(snames))
    _ush = np.bincount(uidx_np, _fl, minlength=len(unames)) / np.maximum(_sp_tot[np.asarray(up_sp)], 1e-300)
    _lsh = np.bincount(lidx_np, _fl, minlength=len(lnames)) / np.maximum(_sp_tot[np.asarray(lo_sp)], 1e-300)
    m_mult = jnp.asarray(np.asarray(m_mult) * (_msh > _thr)); m_up = jnp.asarray(np.asarray(m_up) * (_ush > 0.1 * _thr)); m_lo = jnp.asarray(np.asarray(m_lo) * (_lsh > 0.1 * _thr))
    print(f"  fewer parameters: free multiplet deviations {int(np.asarray(m_mult).sum())}/{len(mnames) - 1}, free upper terms {int(np.asarray(m_up).sum())}/{len(unames)}, free lower terms {int(np.asarray(m_lo).sum())}/{len(lnames)}")
if os.environ.get("STAGE_A_KEYS") and INIT_FROM:
    p = optimize(p0, os.environ["STAGE_A_KEYS"].split(","), n_adam=1500, n_lbfgs=1500, lr=0.02)
    p = optimize(p, None, n_adam=1500, n_lbfgs=2500, lr=0.005)
elif ZONES == 2 and INIT_FROM:
    Z2_KEYS = ("th_lo2", "log_zamp2", "u_fw2", "v_fe_z2")
    p = optimize(p0, Z2_KEYS, n_adam=1500, n_lbfgs=1500, lr=0.02)   # stage A: zone 2 only
    p = optimize(p, None, n_adam=1500, n_lbfgs=2500, lr=0.005)      # stage B: everything, gentle
elif EVAL_ONLY:
    p = p0
elif BOUNDED and INIT_FROM:
    p = optimize(p0, ("log_fwhm_fe3", "v_fe3", "log_sp"), n_adam=1500, n_lbfgs=1500, lr=0.02)  # stage A: re-settle Fe III
    p = optimize(p, None, n_adam=1500, n_lbfgs=2500, lr=0.005)                                 # stage B: everything, gentle
else:
    p = optimize(p0)
if CONT_FROM: p = {**p, **CONT_FIXED}
pl, bc, mg, other, fe = components(p); mod = pl + bc + mg + other + fe
wt_np = np.asarray(WT) * np.ones(len(y)); chi2 = float(np.sum(wt_np * np.asarray((y - mod) / sig) ** 2)); n = int(wt_np.sum())
_k = (np.asarray(w) > 5000) & (np.asarray(w) < 5500) & (wt_np > 0)
print("  chi2/n in 5000-5500 A (unmasked pixels): %.2f" % np.mean(np.asarray((y - mod) / sig)[_k] ** 2))
_kb = (np.asarray(w) > 3550) & (np.asarray(w) < 3950)
if _kb.any(): print("  chi2/n in the Balmer-edge window 3550-3950 A: %.2f; high-order Balmer factor %.2f" % (np.mean(np.asarray((y - mod) / sig)[_kb] ** 2), float(np.exp(p.get("log_ho", 0.0)))))
_ib_, _ig_ = list(BROAD).index("Hb"), list(BROAD).index("Hg")
print(f"  broad H-gamma / H-beta flux ratio: {float(jnp.sum(jnp.exp(p['log_fb'][_ig_])) / jnp.sum(jnp.exp(p['log_fb'][_ib_]))):.3f}")
if MG_HBSHAPE: print(f"  Mg II with H-beta shape: width scale {float(jnp.exp(p['mg_log_scale'])):.2f}, offset {float(p['v_mg']):.0f} km/s, broad flux {float(mg_broad_flux(p)):.0f}")
print(f"  broad Mg II / H-beta second-moment FWHM: {float(mg_fwhm_eff(p)):.0f} / {float(hb_fwhm_eff(p)):.0f} km/s")
if mode == "line" and ZONES == 1:
    _ir = np.asarray(inten_render(p)) * np.asarray(in_fit_range); _fe = _ir[np.asarray(fe_mask) > 0].sum()
    print("  rendered flux / Fe II (2250-5850 A):", {s_: round(float(_ir[spec_np == s_].sum() / _fe), 3) for s_ in ("TiII", "CrII", "FeIII")})
if mode == "line": print("  species amplitudes / Fe II:", {s_: round(float(sp_amp(p)[i_] / sp_amp(p)[IFE]), 3) for i_, s_ in enumerate(snames)})
# Mg II diagnostics on a fine grid: total flux and broad FWHM
wf = jnp.linspace(2650.0, 2950.0, 6001) if LO < 2700 else jnp.linspace(4700.0, 5000.0, 6001); mgb = np.asarray(mgii_broad(p, wf)); wf = np.asarray(wf)
above = wf[mgb >= 0.5 * mgb.max()]; mg_fwhm = (above.max() - above.min()) / MGII * C
mg_flux = float(np.trapezoid(mgb, wf))
fe_mg = float(np.trapezoid(np.interp(wf, np.asarray(grid), np.asarray(metals_grid(p))) * (np.abs(wf - MGII) < MGII * 4000 / C), wf))
print(f"{tag}: chi2/n {chi2/n:.3f} (chi2 {chi2:.0f}, n {n}) | Mg II broad flux {mg_flux:.0f}, FWHM {mg_fwhm:.0f} km/s | metal flux within +-4000 km/s of Mg II {fe_mg:.0f} | Fe FWHM {float(jnp.exp(p['log_fwhm_fe'])):.0f} km/s")
if mode == "line":
    if ZONES == 2:
        fw1, fw2 = zone_widths(p)
        th_up_eff, th_lo_eff = tied(p["th_up"], m_up, up_sp), tied(p["th_lo"], m_lo, lo_sp); th_lo2_eff = tied(p["th_lo2"], m_lo, lo_sp)
        base_z = np.asarray(sp_amp(p)[sidx] * base0 * FILT['v'] / norm_sj[sidx] * jnp.exp(th_up_eff[uidx] + fe_mask * m_mult[midx] * p["theta"][midx]) * (1 - is_fe3))
        z1 = base_z * np.exp(np.asarray(th_lo_eff)[np.asarray(lidx)]); z2 = base_z * np.exp(float(p["log_zamp2"]) + np.asarray(th_lo2_eff)[np.asarray(lidx)])
        print(f"  zone 1: FWHM {float(fw1):.0f} km/s, shift {float(p['v_fe']):.0f}; zone 2: FWHM {float(fw2):.0f} km/s, shift {float(p['v_fe_z2']):.0f}")
        for name, s_ in (("UV lines (< 3500 A)", lwave < 3500), ("optical lines (> 3500 A)", lwave >= 3500)):
            print(f"    {name}: zone-2 (broad) flux fraction {z2[s_].sum() / (z1[s_].sum() + z2[s_].sum()):.2f}")
    if TWIDTH:
        fw_l, lt = line_widths(p); fw_l, lt = np.asarray(fw_l), np.asarray(lt)
        print(f"  width vs optical depth: FWHM = exp({float(p['tw_a']):.2f} + {float(p['tw_b']):+.3f} log10 tau), kT_low {float(np.exp(p['log_kTlo'])):.2f} eV")
        for name, s_ in (("UV lines (< 3500 A)", lwave < 3500), ("optical lines (> 3500 A)", lwave >= 3500)):
            wts = np.asarray(inten_dbg(p))[s_]
            print(f"    {name}: flux-weighted median FWHM {np.average(fw_l[s_], weights=wts + 1e-30):.0f} km/s")
    if EWIDTH:
        print("  FWHM by lower-level energy:", ", ".join(f"{e:.1f} eV: {float(v):.0f}" for e, v in zip(e_center, ewidths(p))), f"km/s | slope b = {float(p['ew_b']):+.2f} per eV | alpha {float(p['alpha']):.2f}")
        print("  lines per E_low bin:", np.bincount(ebin_np, minlength=len(E_EDGES) - 1).tolist())
    if ESCAPE:
        print("  metal FWHM %.0f km/s, Fe III FWHM %.0f km/s, tau0 per species %s" % (float(fwhm_main(p)), float(fwhm_fe3(p)), {sn: round(float(np.exp(p["log_tau0"][i])), 2) for i, sn in enumerate(snames)}))
        tau_l = np.asarray(jnp.exp(p["log_tau0"][sidx] + tied(p["th_lo"], m_lo, lo_sp)[lidx]) * gf_lam)
        print("  line optical depths: median %.2g; fraction thick (tau > 1): UV lines %.2f, optical lines %.2f" % (np.median(tau_l), np.mean(tau_l[lwave < 3500] > 1), np.mean(tau_l[lwave >= 3500] > 1)))
    print(f"  bounded widths: main {300 + 4700 / (1 + np.exp(-float(p['u_fw1']))):.0f} km/s, Fe III {float(fwhm_fe3(p)):.0f} km/s" if BOUNDED else "")
    print(f"  Fe III FWHM {float(jnp.exp(p['log_fwhm_fe3'])):.0f} km/s, shift {float(p['v_fe3']):.0f} km/s; species amplitudes / Fe II:",
          {sn: round(float(np.exp(p['log_sp'][i] - p['log_sp'][IFE])), 3) for i, sn in enumerate(snames)})
species_parts = {}
if mode == "line":
    for _s in snames:
        FILT["v"] = jnp.asarray((spec_np == _s).astype(float))
        species_parts[f"fe_{_s}"] = np.asarray(jnp.interp(w, grid, metals_grid(p)))
    FILT["v"] = jnp.ones(len(lwave))
out = dict(w=w_np, y=y_np, sig=np.asarray(sig), model=np.asarray(mod), pl=np.asarray(pl), bc=np.asarray(bc), mg=np.asarray(mg), other=np.asarray(other),
           lines=np.asarray(mg + other), fe=np.asarray(fe), params={kk_: np.asarray(v) for kk_, v in p.items()}, chi2=chi2, n=n, z=s["z"],
           mg_flux=mg_flux, mg_fwhm=mg_fwhm, fe_under_mg=fe_mg)
out.update(species_parts)
if mode == "line":
    out["mnames"], out["unames"], out["lnames"] = mnames, unames, lnames
    out["masks"] = dict(m_mult=np.asarray(m_mult), m_up=np.asarray(m_up), m_lo=np.asarray(m_lo))
    out["line_keys"] = LINE_KEYS_ALL; out["line_flux_free"] = np.asarray(inten_dbg(p))
    out["line_flux"] = np.asarray(inten_render(p)) if ZONES == 1 else out["line_flux_free"]
pickle.dump(out, open(f"{D}/data/fitopt_{tag}.pkl", "wb"))
