"""Select bridge-slice quasars (0.6 < z < 0.75) spanning the EV1 plane, with S/N, BAL, host and careful reddening cuts."""
import numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
from astropy.table import Table
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
D = "/Users/colinburke/research/feii_template"
t = Table.read(f"{D}/data/vac_bridge_z060_075.fits"); n0 = len(t)
# one row per object: highest S/N
o = np.lexsort((-t["SNR_ALL_MEDIAN"], t["TARGETID"])); t = t[o]; _, first = np.unique(t["TARGETID"], return_index=True); t = t[first]
log = [f"{n0} spectra, {len(t)} unique objects at 0.6 < z < 0.75"]
def cut(mask, why):
    global t
    log.append(f"  {why}: {mask.sum()} of {len(t)} kept"); t = t[mask]
hb = np.asarray(t["HBETA_BR"]); cut((hb[:, 4] > 0) & (hb[:, 3] > 0) & (np.asarray(t["FE_OPT_EW"])[:, 0] >= 0) & (t["LOGL3000"] > 0) & (t["LOGL5100"] > 0) & (t["LOGL2500"] > 0), "valid H-beta, Fe II and continuum measurements")
cut(t["SNR_ALL_MEDIAN"] >= 15, "median S/N per pixel >= 15")
cut(t["BAL_FLAG"] != 1, "not flagged BAL (BAL_FLAG is -1 = not evaluated at this z; Mg II troughs screened later)")
cut((t["FRAC_HOST_5100"] < 0.2), "host fraction at 5100 A < 0.2 (or -1: no host decomposition)")
cut(t["EBV"] < 0.08, "Galactic E(B-V) < 0.08")
# continuum colors (LOGL = log lambda L_lambda); alpha_nu = -1 - dlog(lambda L_lambda)/dlog(lambda)
a_opt = -1 - (t["LOGL5100"] - t["LOGL3000"]) / np.log10(5100 / 3000)
a_uv = -1 - (t["LOGL3000"] - t["LOGL2500"]) / np.log10(3000 / 2500)
a_pl = -2 - np.asarray(t["CONTI_PARA"])[:, 1]  # PyQSOFit f_lambda power-law slope -> alpha_nu
h, e = np.histogram(a_opt, bins=np.arange(-2.0, 1.01, 0.05)); peak = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
red_lim = peak - 0.3
log.append(f"  alpha_nu(3000-5100): blue peak {peak:.2f}, median {np.median(a_opt):.2f}; cut at {red_lim:.2f} (about E(B-V) < 0.1, SMC)")
d_uv = a_uv - a_opt; d_med = np.median(d_uv); d_sig = 1.4826 * np.median(np.abs(d_uv - d_med))
uv_ok = np.abs(d_uv - d_med) < 2.5 * d_sig
log.append(f"  UV-optical color difference: median {d_med:+.2f}, robust sigma {d_sig:.2f}; keep within 2.5 sigma (flags curvature from dust or bad continuum)")
all_t, all_a, all_auv = t.copy(), a_opt.copy(), a_uv.copy()
cut((a_opt > red_lim) & uv_ok, "not reddened (optical color above the cut and normal UV-optical curvature; PyQSOFit slope not used: degenerate with its polynomial)")
a_sel = -1 - (t["LOGL5100"] - t["LOGL3000"]) / np.log10(5100 / 3000)
# EV1 grid
rfe = np.asarray(t["FE_OPT_EW"])[:, 0] / np.asarray(t["HBETA_BR"])[:, 4]; fw = np.asarray(t["HBETA_BR"])[:, 3]
t["R_FEII"] = rfe; t["FWHM_HB"] = fw; t["ALPHA_NU"] = a_sel
RB, FB = [0, 0.5, 1.0, 1.5, 2.5], [1000, 2000, 3500, 5000, 8000]
pick = []
log.append("  EV1 grid (rows R_FeII, columns FWHM H-beta): available / selected")
for i in range(4):
    row = []
    for j in range(4):
        m = np.where((rfe >= RB[i]) & (rfe < RB[i + 1]) & (fw >= FB[j]) & (fw < FB[j + 1]))[0]
        best = m[np.argsort(-np.asarray(t["SNR_ALL_MEDIAN"])[m])][:3]; pick += list(best); row.append(f"{len(m):5d}/{len(best)}")
    log.append(f"    R {RB[i]:.1f}-{RB[i+1]:.1f}: " + "  ".join(row))
print("\n".join(log))
s = t[np.array(pick, dtype=int)]
s.write(f"{D}/data/bridge_sample.fits", overwrite=True)
log.append(f"selected {len(s)} objects; S/N {np.min(s['SNR_ALL_MEDIAN']):.0f}-{np.max(s['SNR_ALL_MEDIAN']):.0f}")
print("\n".join(log)); open(f"{D}/data/bridge_selection_log.txt", "w").write("\n".join(log))
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].hist(all_a, bins=np.arange(-2.0, 1.01, 0.05), color="0.6", label="after S/N, BAL, host, Galactic cuts")
ax[0].axvline(peak, color="C0", label=f"blue peak {peak:.2f}"); ax[0].axvline(red_lim, color="C3", ls="--", label=f"cut {red_lim:.2f}")
ax[0].set_xlabel(r"$\alpha_\nu$ (3000-5100 Å)"); ax[0].set_ylabel("Objects"); ax[0].legend(fontsize=9)
ax[1].scatter(all_a, all_auv, s=2, color="0.6", rasterized=True); ax[1].plot([-2, 1], [-2, 1], "k--", lw=0.8)
xx = np.array([-2, 1]); [ax[1].plot(xx, xx + d_med + s_ * 2.5 * d_sig, "k:", lw=0.8) for s_ in (-1, 1)]; ax[1].axvline(red_lim, color="C3", ls="--")
ax[1].set_xlim(-2, 1); ax[1].set_ylim(-3, 2); ax[1].set_xlabel(r"$\alpha_\nu$ (3000-5100 Å)"); ax[1].set_ylabel(r"$\alpha_\nu$ (2500-3000 Å)")
ax[2].scatter(fw, rfe, s=2, color="0.6", label="passing all cuts", rasterized=True); ax[2].scatter(s["FWHM_HB"], s["R_FEII"], s=30, color="C3", label="selected")
for x in FB: ax[2].axvline(x, color="0.8", lw=0.6)
for yv in RB: ax[2].axhline(yv, color="0.8", lw=0.6)
ax[2].set_xscale("log"); ax[2].set_xlim(800, 10000); ax[2].set_ylim(0, 2.6); ax[2].set_xlabel(r"broad H$\beta$ FWHM (km s$^{-1}$)"); ax[2].set_ylabel(r"$R_{\rm FeII}$"); ax[2].legend(fontsize=9)
fig.savefig(f"{D}/figures/bridge_selection.pdf", bbox_inches="tight")
