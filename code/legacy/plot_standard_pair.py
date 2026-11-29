"""Line model and BG92 decompositions of one spectrum, stacked, in the jaxsedfit plot_fig style."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/colinburke/research/jaxsedfit-xlapool/src")
from jaxsedfit.plotting import PLOT_COLORS, _STANDARDIZED_RESIDUAL_LABEL
from jaxsedfit.spectral_plotting import style_axis
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
D = "/Users/colinburke/research/feii_template"; sid = sys.argv[1]
MODELS = [("B_metals", "Custom line model (Kurucz Fe II, Ti II, Cr II, Fe III)"), ("bg92_v2", "BG92 + UV templates (jaxqsofit)")]
s = pickle.load(open(f"{D}/data/{sid}.pkl", "rb"))
rw = s["wave"] / (1 + s["z"]); fl = s["flux"] * (1 + s["z"]); ok = (s["ivar"] > 0) & (rw > 2150) & (rw < 5950)
fig, axes = plt.subplots(5, 1, sharex=True, figsize=(15, 13.5), gridspec_kw={"height_ratios": [4.0, 1.2, 0.35, 4.0, 1.2], "hspace": 0.06})
for k, (tag, title) in enumerate(MODELS):
    f = pickle.load(open(f"{D}/data/fit_{sid}_{tag}.pkl", "rb")); ax, axr = axes[3 * k], axes[3 * k + 1]
    br = np.where(np.diff(f["w"]) > 5)[0] + 1
    g = lambda y: np.insert(y, br, np.nan); wg = g(f["w"])
    ax.axvspan(3550, 3950, color="0.92", zorder=0, label="masked (Balmer edge)")
    ax.plot(rw[ok], fl[ok], color=PLOT_COLORS["data"], lw=0.6, label="data", zorder=2, rasterized=True)
    ax.plot(wg, g(f["model"]), color=PLOT_COLORS["model"], lw=1.8, label="total model", zorder=6, rasterized=True)
    ax.plot(wg, g(f["pl"]), color=PLOT_COLORS["agn_disk"], lw=1.5, label="power law", zorder=5)
    ax.plot(wg, g(f["fe"]), color=PLOT_COLORS["feii"], lw=1.2, label="Fe II (+ other metals)" if k == 0 else "Fe II", zorder=5)
    ax.plot(wg, g(f["bc"]), color=PLOT_COLORS["balmer"], lw=1.2, label="Balmer continuum", zorder=5)
    ax.plot(wg, g(f["lines"]), color=PLOT_COLORS["agn_lines"], lw=1.0, label="total lines", zorder=4)
    ax.set_xlim(2150, 5950); ax.set_ylim(-5, 175)
    for label, lam0 in (("MgII", 2798.75), ("H$\\beta$", 4862.68)):
        ax.axvline(lam0, color="gray", ls="--", lw=0.8, alpha=0.35, zorder=1)
        ax.text(lam0 - 38, 172, label, rotation=90, va="top", ha="center", fontsize=12, color="dimgray")
    ax.set_title(f"{title}:  $\\chi^2/N$ = {f['chi2'] / f['n']:.2f}", fontsize=16, loc="left")
    axr.plot(wg, g((f["y"] - f["model"]) / f["sig"]), color="gray", ls="dotted", lw=1.0); axr.axhline(0.0, color="k", ls="--", lw=0.8); axr.set_ylim(-6, 6)
    axr.set_ylabel(_STANDARDIZED_RESIDUAL_LABEL, fontsize=16)
    ax.set_ylabel(r"$f_{\lambda}$ (10$^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)", fontsize=16)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=11, ncol=2)
    for a in (ax, axr): style_axis(a)
axes[2].set_visible(False)
axes[-1].set_xlabel("Rest-frame wavelength (Å)", fontsize=20)
fig.savefig(f"{D}/figures/standard_{sid}_line_model_vs_bg92.pdf", bbox_inches="tight")
