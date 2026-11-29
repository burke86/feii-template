"""Zoom on a rest-frame range: data, total models, metal components, residuals; ticks at the strongest model lines."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, "/Users/colinburke/research/jaxsedfit-xlapool/src")
from jaxsedfit.plotting import PLOT_COLORS, _STANDARDIZED_RESIDUAL_LABEL
from jaxsedfit.spectral_plotting import style_axis
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
SPECIES = [("fe_FeII", "Fe II", "#38a169", "-"), ("fe_TiII", "Ti II", "#805ad5", "-"), ("fe_CrII", "Cr II", "#b7791f", "-"), ("fe_FeIII", "Fe III", "#319795", "--")]
D = "/Users/colinburke/research/feii_template"
lo, hi = float(sys.argv[1]), float(sys.argv[2]); out = sys.argv[3]
MODELS = [tuple(x.split(":")) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [("opt_line_free", "Line model, free width", "C3"), ("opt_line_fix1250", "Line model, width fixed at 1250 km/s", "C1"), ("opt_bg92", "BG92 optical template", "C0")]
fits = {t: pickle.load(open(f"{D}/data/fitopt_{t}.pkl", "rb")) for t, _, _ in MODELS}
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(15, 11), gridspec_kw={"height_ratios": [3.2, 2.2, 1.6], "hspace": 0.05})
f0 = fits[MODELS[0][0]]; w = f0["w"]; k = (w > lo) & (w < hi)
ax[0].plot(w[k], f0["y"][k], color=PLOT_COLORS["data"], lw=0.7, label="data", rasterized=True)
for t, lab, c in MODELS:
    f = fits[t]; r = (f["y"] - f["model"]) / f["sig"]; wf_ = f["w"]; kf = (wf_ > lo) & (wf_ < hi)
    ax[0].plot(wf_[kf], f["model"][kf], color=c, lw=1.5, label=f"{lab} ($\\chi^2/N$ in range {np.mean(r[kf]**2):.2f})")
    ax[1].plot(wf_[kf], f["fe"][kf], color=c, lw=1.6, label=f"{lab}: all metals")
    if "fe_FeII" in f:
        for key, slab, _col, _ls in SPECIES[1:]:  # Ti II, Cr II, Fe III of this model, in the model color
            if key in f and np.max(np.abs(f[key][kf])) > 0.05:
                ax[1].plot(wf_[kf], f[key][kf], color=c, lw=1.0, ls={"Ti II": "--", "Cr II": ":", "Fe III": "-."}[slab], label=f"{lab}: {slab}")
    ax[2].plot(wf_[kf], uniform_filter1d(r, 15)[kf], color=c, lw=1.0)
# data minus everything except the metals: the metal emission the data want
fb = fits[[m[0] for m in MODELS if "bg92" in m[0]][0]]; target = fb["y"] - (fb["model"] - fb["fe"]); kb = (fb["w"] > lo) & (fb["w"] < hi)
ax[1].plot(fb["w"][kb], uniform_filter1d(target, 9)[kb], color="0.55", lw=0.7, zorder=0, label="data − (BG92 continuum + lines), 9-px mean")
# ticks at the strongest lines of the free line model in this range
L = np.load(f"{D}/data/lines_FeII_hot.npz"); sel = (L["wave"] > lo) & (L["wave"] < hi)
top = np.argsort(L["loggf"][sel] - 1.5 * L["elo"][sel])[::-1][:25]
for i in top:
    lam = L["wave"][sel][i]; ax[1].axvline(lam, ymin=0.9, ymax=1.0, color="k", lw=0.8)
ax[1].text(lo + 3, ax[1].get_ylim()[1] * 0.97, "ticks: strongest Kurucz Fe II lines (gf, low E_low)", fontsize=10, va="top")
ax[2].axhline(0, color="k", ls="--", lw=0.8); ax[2].set_ylim(-4, 4)
ax[0].set_ylabel(r"$f_{\lambda}$ (10$^{-17}$ cgs Å$^{-1}$)", fontsize=16); ax[1].set_ylabel("Metal emission", fontsize=16)
ax[2].set_ylabel("Std. Resid.\n(15-px mean)", fontsize=14); ax[2].set_xlabel("Rest-frame wavelength (Å)", fontsize=18)
ax[0].legend(fontsize=10, loc="upper right"); ax[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.88))
ax[0].set_xlim(lo, hi)
for a in ax: style_axis(a)
fig.savefig(f"{D}/figures/{out}.pdf", bbox_inches="tight")
