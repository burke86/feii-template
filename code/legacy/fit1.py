"""Fit one DESI quasar spectrum with one of three Fe II models.

lines : Kurucz line list. Relative strengths within a multiplet follow gf exp(-E_up/kT);
        each multiplet has a free log-strength deviation theta ~ N(0, 1) from that baseline.
bg92  : jaxqsofit templates (Vestergaard & Wilkes 2001 / Salviander 2006 / Tsuzuki 2006 UV + Boroson & Green 1992 optical), free UV and optical norms.
bv08  : jaxsedfit Bruhweiler & Verner (2008) template, free norms below and above 3500 A.

All Fe II models are rendered on a common ln(lambda) grid (10 km/s) and broadened by FFT
convolution, so memory stays O(grid). Usage: fit1.py <spectrum id prefix> <mode>
"""
import sys, pickle, os
import numpy as np
import jax, jax.numpy as jnp, optax
from scipy.ndimage import median_filter
jax.config.update("jax_enable_x64", True)
C = 299792.458
D = "/Users/colinburke/research/feii_template"
sid, mode = sys.argv[1], sys.argv[2]
s = pickle.load(open(f"{D}/data/{sid}.pkl", "rb"))
LO, HI = 2200.0, 5900.0
rw = s["wave"] / (1 + s["z"]); f = s["flux"] * (1 + s["z"]); iv = s["ivar"] / (1 + s["z"]) ** 2
m = (iv > 0) & (rw > LO) & (rw < HI) & ~((rw > 3550) & (rw < 3950))  # high-order Balmer lines not modeled yet
w, y, sig = rw[m], f[m], 1 / np.sqrt(iv[m])
good = np.abs(y - median_filter(y, 31)) < 6 * sig  # sky and cosmic-ray spikes
w, y, sig = (jnp.asarray(a[good]) for a in (w, y, sig))

# common grid and FFT broadening
DV = 10.0
grid_np = np.exp(np.arange(np.log(LO - 250), np.log(HI + 250), DV / C)); NG = len(grid_np); grid = jnp.asarray(grid_np)
NFFT = 1 << int(np.ceil(np.log2(NG + 2000)))
vk = (jnp.fft.fftfreq(NFFT) * NFFT) * DV  # signed velocity offset per FFT bin
import os
FE_PROFILE = os.environ.get("FE_PROFILE", "gauss")
def broaden(spec_grid, fwhm, profile="gauss"):
    if profile == "lorentz":
        ker = 1.0 / (1.0 + (2.0 * vk / fwhm) ** 2)
    else:
        ker = jnp.exp(-0.5 * (vk / (fwhm / 2.3548)) ** 2)
    ker = ker / ker.sum()
    return jnp.fft.irfft(jnp.fft.rfft(spec_grid, NFFT) * jnp.fft.rfft(ker), NFFT)[:NG]

BROAD = {"MgII_a": 2796.35, "MgII_b": 2803.53, "Hd": 4102.89, "Hg": 4341.69, "HeI4472": 4472.73, "HeII": 4687.02, "Hb": 4862.68, "HeI": 5877.25}
NARROW = {"NeV": 3426.86, "OIII4363": 4364.44, "Hb_n": 4862.68, "OIII_a": 4960.30, "OIII_b": 5008.24, "FeVII": 5722.30}
def gauss(wave, center, fwhm, flux):
    sd = fwhm / 2.3548 / C * center
    return flux * jnp.exp(-0.5 * ((wave - center) / sd) ** 2) / (jnp.sqrt(2 * jnp.pi) * sd)
def balmer_raw(l):
    b = 1 / l ** 5 / (jnp.exp(1.4388e8 / (l * 15000.0)) - 1)  # Te = 15000 K, tau = 1 at the edge
    return jnp.where(l < 3646.0, b * (1 - jnp.exp(-(l / 3646.0) ** 3)), 0.0)
BC_GRID = balmer_raw(grid) / balmer_raw(jnp.asarray(3000.0))

if mode == "multi":
    # Several species. I_line = A_species * P(upper term) * E(lower term) * gf / lambda^3 [* exp(theta_multiplet) for Fe II].
    files = os.environ.get("FE_LINES", "lines_FeII_hot").split(",")
    parts = [np.load(f"{D}/data/{fn}.npz") for fn in files]
    cat = lambda key: np.concatenate([P[key] for P in parts])
    lwave, lgf_np, mult_np = cat("wave"), cat("loggf"), cat("mult")
    k = (lwave > LO - 200) & (lwave < HI + 200); lwave, lgf_np, mult_np = lwave[k], lgf_np[k], mult_np[k]
    spec_np = np.array([m.split(":")[0] for m in mult_np]); snames, sidx = np.unique(spec_np, return_inverse=True)
    lo_t = np.array([m.split("-")[0] for m in mult_np]); up_t = np.array([m.split("-", 1)[1] for m in mult_np])
    lnames, lidx = np.unique(lo_t, return_inverse=True); unames, uidx = np.unique(up_t, return_inverse=True)
    is_fe = spec_np == "FeII"; mnames, midx = np.unique(np.where(is_fe, mult_np, "other"), return_inverse=True)
    fe_mask = jnp.asarray(is_fe.astype(float))
    lw, lgf, lidx, uidx, midx, sidx = (jnp.asarray(a) for a in (lwave, lgf_np, lidx, uidx, midx, sidx))
    base0 = 10 ** lgf / (lw / 4500.0) ** 3
    norm_s = jax.ops.segment_sum(base0, sidx, len(snames))
    print(f"{len(lw)} lines; species {list(snames)}; {len(unames)} upper terms, {len(lnames)} lower terms, {int(is_fe.sum())} Fe II lines in {len(mnames)-1} multiplets")
    def feii_grid(p):
        dev = p["th_up"][uidx] + p["th_lo"][lidx] + fe_mask * p["theta"][midx]
        inten = jnp.exp(p["log_sp"][sidx]) * base0 / norm_s[sidx] * jnp.exp(dev)
        out = 0.0
        for part, sel in enumerate((is_uv, 1.0 - is_uv)):  # separate kinematics for UV (< 3500 A) and optical lines
            x = jnp.log(lw * (1 + p["v_fe2"][part] / C) / grid_np[0]) / (DV / C); i0 = jnp.floor(x).astype(int); fr = x - i0
            g = jnp.zeros(NG).at[i0].add(sel * inten * (1 - fr)).at[i0 + 1].add(sel * inten * fr)
            out = out + broaden(g / (grid * (DV / C)), jnp.exp(p["log_fwhm_fe2"][part]), FE_PROFILE)
        return out
    is_uv = jnp.asarray((lwave < 3500).astype(float))
    sp0 = jnp.array([jnp.log(3000.0) if s == "FeII" else jnp.log(150.0) for s in snames])
    fe0 = {"theta": jnp.zeros(len(mnames)), "th_up": jnp.zeros(len(unames)), "th_lo": jnp.zeros(len(lnames)), "log_sp": sp0,
           "log_fwhm_fe": jnp.log(1800.0), "v_fe": 0.0, "log_fwhm_fe2": jnp.log(jnp.array([2500.0, 1500.0])), "v_fe2": jnp.zeros(2)}
elif mode in ("terms", "terms_mult"):
    # I_line = P(upper term) * E(lower term) * gf / lambda^3 : optically thin branching (g_u A h nu ∝ gf / lambda^3)
    # times a free population per upper term and a free escape (optical-depth) factor per lower term.
    L = np.load(f"{D}/data/" + os.environ.get("FE_LINES", "feii_lines") + ".npz"); k = (L["wave"] > LO - 200) & (L["wave"] < HI + 200)
    lo_t = np.array([m.split("-")[0] for m in L["mult"][k]]); up_t = np.array([m.split("-")[1] for m in L["mult"][k]])
    lnames, lidx = np.unique(lo_t, return_inverse=True); unames, uidx = np.unique(up_t, return_inverse=True)
    mnames, midx = np.unique(L["mult"][k], return_inverse=True)
    lw, lgf, lidx, uidx, midx = (jnp.asarray(a) for a in (L["wave"][k], L["loggf"][k], lidx, uidx, midx))
    print(f"{int(k.sum())} lines, {len(unames)} upper terms, {len(lnames)} lower terms")
    base0 = 10 ** lgf / (lw / 4500.0) ** 3
    def feii_grid(p):
        inten = jnp.exp(p["log_fe"]) * base0 * jnp.exp(p["th_up"][uidx] + p["th_lo"][lidx] + (p["theta"][midx] if mode == "terms_mult" else 0.0)) / jnp.sum(base0)
        x = jnp.log(lw * (1 + p["v_fe"] / C) / grid_np[0]) / (DV / C); i0 = jnp.floor(x).astype(int); fr = x - i0
        g = jnp.zeros(NG).at[i0].add(inten * (1 - fr)).at[i0 + 1].add(inten * fr)
        return broaden(g / (grid * (DV / C)), jnp.exp(p["log_fwhm_fe"]), FE_PROFILE)
    fe0 = {"theta": jnp.zeros(len(mnames))} if mode == "terms_mult" else {}
    fe0 = {**fe0, "th_up": jnp.zeros(len(unames)), "th_lo": jnp.zeros(len(lnames)), "log_fe": jnp.log(3000.0), "log_fwhm_fe": jnp.log(1800.0), "v_fe": 0.0}
elif mode == "lines":
    L = np.load(f"{D}/data/" + os.environ.get("FE_LINES", "feii_lines") + ".npz"); k = (L["wave"] > LO - 200) & (L["wave"] < HI + 200)
    mnames, midx = np.unique(L["mult"][k], return_inverse=True); NM = len(mnames)
    lw, lgf, eup, midx = (jnp.asarray(a) for a in (L["wave"][k], L["loggf"][k], L["eup"][k], midx))
    print(f"{int(k.sum())} lines, {NM} multiplets")
    def feii_grid(p):
        base = 10 ** lgf * jnp.exp(-eup / jnp.exp(p["log_kT"]))
        inten = jnp.exp(p["log_fe"]) * base * jnp.exp(p["theta"][midx]) / jnp.sum(base)
        # deposit onto the grid with linear weights at the shifted positions (flux per A -> divide by pixel width)
        x = jnp.log(lw * (1 + p["v_fe"] / C) / grid_np[0]) / (DV / C); i0 = jnp.floor(x).astype(int); fr = x - i0
        dl = grid * (DV / C)
        g = jnp.zeros(NG).at[i0].add(inten * (1 - fr)).at[i0 + 1].add(inten * fr)
        return broaden(g / dl, jnp.exp(p["log_fwhm_fe"]), FE_PROFILE)
    fe0 = {"log_kT": jnp.log(1.0), "theta": jnp.zeros(NM), "log_fe": jnp.log(3000.0), "log_fwhm_fe": jnp.log(1800.0), "v_fe": 0.0}
else:
    if mode == "bg92":
        uv = np.genfromtxt("/Users/colinburke/research/jaxqsofit/src/jaxqsofit/data/fe_uv.txt"); op = np.genfromtxt("/Users/colinburke/research/jaxqsofit/src/jaxqsofit/data/fe_optical.txt")
        twu, tfu = 10 ** uv[:, 0], np.maximum(uv[:, 1], 0); two, tfo = 10 ** op[:, 0], np.maximum(op[:, 1], 0)
        kk = (two > 3686) & (two < 7484); temps = [(twu, tfu / tfu.max()), (two[kk], tfo[kk] / tfo[kk].max())]
        intrinsic = 900.0  # I Zw 1 width already in the templates
    else:
        bv = np.loadtxt("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/templates/Fe_d11-m20-20.5.txt")
        bw = bv[:, 0] / (4593.4 / 4575.0); bl = bv[:, 1] / bv[:, 0] ** 2; bl = bl / bl.max()
        temps = [(bw[bw < 3500], bl[bw < 3500]), (bw[bw >= 3500], bl[bw >= 3500])]
        intrinsic = 0.0
    T = jnp.asarray(np.stack([np.interp(grid_np, tw, tf, left=0, right=0) for tw, tf in temps]))
    def feii_grid(p):
        shifted = jax.vmap(lambda t: jnp.interp(grid, grid * (1 + p["v_fe"] / C), t))(T)
        return broaden(jnp.exp(p["log_fe_parts"]) @ shifted, jnp.exp(p["log_fwhm_fe"]))
    fe0 = {"log_fe_parts": jnp.log(jnp.array([20.0, 20.0])), "log_fwhm_fe": jnp.log(np.sqrt(max(1800.0 ** 2 - intrinsic ** 2, 300.0 ** 2))), "v_fe": 0.0}

FLOOR = os.environ.get("FLOOR", "0") == "1"
KNOTS = jnp.linspace(LO, HI, 16)
def components(p):
    fe = jnp.interp(w, grid, feii_grid(p))
    if FLOOR: fe = fe + jnp.exp(jnp.interp(w, KNOTS, p["log_floor"]))
    pl = jnp.exp(p["log_pl"]) * (w / 3000.0) ** p["alpha"]
    bc = jnp.exp(p["log_bc"]) * jnp.interp(w, grid, broaden(BC_GRID, jnp.exp(p["log_fwhm_b"][0])))
    lines = 0.0
    for i, c0 in enumerate(BROAD.values()):
        for j in range(2):  # two broad components with kinematics shared by all broad lines
            lines = lines + gauss(w, c0 * (1 + p["v_b"][j] / C), jnp.exp(p["log_fwhm_b"][j]), jnp.exp(p["log_fb"][i, j]))
    names = list(NARROW)
    for i, (nm, c0) in enumerate(NARROW.items()):
        fl = jnp.exp(p["log_fn"][names.index("OIII_b")]) / 2.98 if nm == "OIII_a" else jnp.exp(p["log_fn"][i])
        lines = lines + gauss(w, c0 * (1 + p["v_n"] / C), jnp.exp(p["log_fwhm_n"]), fl)
    return pl, bc, lines, fe
def model(p): return sum(components(p))

p0 = {"log_pl": jnp.log(float(np.median(np.asarray(y)[(np.asarray(w) > 2950) & (np.asarray(w) < 3050)]))), "alpha": -1.5, "log_bc": jnp.log(5.0),
      "v_b": jnp.array([0.0, 0.0]), "log_fwhm_b": jnp.log(jnp.array([2000.0, 6000.0])), "log_fb": jnp.full((len(BROAD), 2), jnp.log(300.0)),
      "log_fn": jnp.full(len(NARROW), jnp.log(30.0)), "v_n": 0.0, "log_fwhm_n": jnp.log(500.0), **fe0}
if FLOOR: p0["log_floor"] = jnp.full(16, jnp.log(0.5))
def loss(p):
    r = 0.5 * jnp.sum(((y - model(p)) / sig) ** 2)
    if mode == "lines": r += 0.5 * jnp.sum(p["theta"] ** 2)
    if mode == "terms_mult": r += 0.5 * jnp.sum(p["theta"] ** 2)
    if mode == "multi":
        r += 0.5 * jnp.sum(p["theta"][:-1] ** 2) + 0.5 * jnp.sum((p["th_up"] / 3.0) ** 2) + 0.5 * jnp.sum((p["th_lo"] / 3.0) ** 2)
    if FLOOR: r += 0.5 * jnp.sum((jnp.diff(p["log_floor"], 2) / 0.3) ** 2)
    if "v_fe2" in p: r += 0.5 * jnp.sum((p["v_fe2"] / 1000) ** 2)
    if mode in ("terms", "terms_mult"): r += 0.5 * jnp.sum((p["th_up"] / 3.0) ** 2) + 0.5 * jnp.sum((p["th_lo"] / 3.0) ** 2)
    r += 0.5 * ((p["log_fwhm_n"] - jnp.log(500.0)) / 0.7) ** 2 + 0.5 * (p["v_n"] / 300) ** 2 + 0.5 * (p["v_fe"] / 1000) ** 2
    r += 0.5 * (p["v_b"][0] / 1000) ** 2 + 0.5 * (p["v_b"][1] / 2000) ** 2
    r += 0.5 * ((p["log_fwhm_b"][0] - jnp.log(2000.0)) / 1.0) ** 2 + 0.5 * ((p["log_fwhm_b"][1] - jnp.log(6000.0)) / 0.7) ** 2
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
for i in range(3000):
    p, st, l = adam_step(p, st)
    if i % 1000 == 0: print("adam", i, float(l), flush=True)
st = lb.init(p)
for i in range(2000):
    p, st, l = lb_step(p, st)
print("final loss", float(l))
pl, bc, lines, fe = components(p); mod = pl + bc + lines + fe
chi2 = float(jnp.sum(((y - mod) / sig) ** 2)); n = len(y)
if "log_fwhm_fe2" in p: print("UV / optical Fe FWHM", np.round(np.exp(np.asarray(p["log_fwhm_fe2"]))), "shifts", np.round(np.asarray(p["v_fe2"])))
print(f"{mode} {FE_PROFILE}: chi2 {chi2:.0f}, n {n}, chi2/n {chi2/n:.3f}, Fe FWHM {float(jnp.exp(p['log_fwhm_fe'])):.0f} km/s, v_fe {float(p['v_fe']):.0f} km/s, alpha {float(p['alpha']):.2f}")
out = dict(w=np.asarray(w), y=np.asarray(y), sig=np.asarray(sig), model=np.asarray(mod), pl=np.asarray(pl), bc=np.asarray(bc), lines=np.asarray(lines), fe=np.asarray(fe),
           params={k: np.asarray(v) for k, v in p.items()}, chi2=chi2, n=n, z=s["z"])
if mode == "lines": out["mnames"] = mnames
if mode in ("terms", "terms_mult", "multi"): out["mnames"] = mnames; out["unames"], out["lnames"] = unames, lnames
tag = os.environ.get("TAG") or (mode + ("_lorentz" if FE_PROFILE == "lorentz" and mode not in ("bg92", "bv08") else "") + ("_" + os.environ["FE_LINES"] if "FE_LINES" in os.environ else ""))
out["floor"] = np.asarray(jnp.exp(jnp.interp(w, KNOTS, p["log_floor"]))) if FLOOR else np.zeros(len(w))
pickle.dump(out, open(f"{D}/data/fit_{sid}_{tag}.pkl", "wb"))
