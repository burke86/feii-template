"""Single-panel spectral decomposition in the jaxsedfit plot_fig style (colors, layout, labels)."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/colinburke/research/jaxsedfit-xlapool/src")
from jaxsedfit.plotting import PLOT_COLORS, _STANDARDIZED_RESIDUAL_LABEL
from jaxsedfit.spectral_plotting import style_axis
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
D = "/Users/colinburke/research/feii_template"; sid, tag, title = sys.argv[1], sys.argv[2], sys.argv[3]
f = pickle.load(open(f"{D}/data/fit_{sid}_{tag}.pkl", "rb")); s = pickle.load(open(f"{D}/data/{sid}.pkl", "rb"))
rw = s["wave"] / (1 + s["z"]); fl = s["flux"] * (1 + s["z"]); ok = (s["ivar"] > 0) & (rw > 2150) & (rw < 5950)
w = f["w"]
def gaps(x, *ys):  # break curves across masked stretches
    br = np.where(np.diff(x) > 5)[0] + 1
    return np.insert(x, br, np.nan), [np.insert(y, br, np.nan) for y in ys]
wg, (mod, pl, bc, lines, fe, resid) = gaps(w, f["model"], f["pl"], f["bc"], f["lines"], f["fe"], (f["y"] - f["model"]) / f["sig"])
fig, (ax, axr) = plt.subplots(2, 1, sharex=True, figsize=(15, 8), gridspec_kw={"height_ratios": [4.0, 1.2], "hspace": 0.05})
ax.axvspan(3550, 3950, color="0.92", zorder=0, label="masked (Balmer edge)")
ax.plot(rw[ok], fl[ok], color=PLOT_COLORS["data"], lw=0.6, label="data", zorder=2, rasterized=True)
ax.plot(wg, mod, color=PLOT_COLORS["model"], lw=1.8, label="total model", zorder=6, rasterized=True)
ax.plot(wg, pl, color=PLOT_COLORS["agn_disk"], lw=1.5, label="power law", zorder=5)
ax.plot(wg, fe, color=PLOT_COLORS["feii"], lw=1.2, label=f"Fe II ({title})", zorder=5)
ax.plot(wg, bc, color=PLOT_COLORS["balmer"], lw=1.2, label="Balmer continuum", zorder=5)
ax.plot(wg, lines, color=PLOT_COLORS["agn_lines"], lw=1.0, label="total lines", zorder=4)
ax.set_xlim(2150, 5950); ax.set_ylim(-5, 175)
for label, lam0 in (("MgII", 2798.75), ("H$\\beta$", 4862.68)):
    ax.axvline(lam0, color="gray", ls="--", lw=0.8, alpha=0.35, zorder=1)
    ax.text(lam0 - 38, 175 * 0.985, label, rotation=90, va="top", ha="center", fontsize=12, color="dimgray")
ax.text(0.015, 0.04, rf"$\chi^2/N$ = {f['chi2'] / f['n']:.2f}", transform=ax.transAxes, fontsize=14)
axr.plot(wg, resid, color="gray", ls="dotted", lw=1.0); axr.axhline(0.0, color="k", ls="--", lw=0.8); axr.set_ylim(-6, 6)
axr.set_ylabel(_STANDARDIZED_RESIDUAL_LABEL, fontsize=20); axr.set_xlabel("Rest-frame wavelength (Å)", fontsize=20)
ax.set_ylabel(r"$f_{\lambda}$ (10$^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)", fontsize=20)
ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=12, ncol=2)
for a in (ax, axr): style_axis(a)
fig.savefig(f"{D}/figures/standard_{sid}_{tag}.pdf", bbox_inches="tight")
