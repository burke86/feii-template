"""Two-stage fit decomposition in the jaxsedfit plot_fig style, with the line windows shaded."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/colinburke/research/jaxsedfit-xlapool/src")
from jaxsedfit.plotting import PLOT_COLORS, _STANDARDIZED_RESIDUAL_LABEL
from jaxsedfit.spectral_plotting import style_axis
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
D = "/Users/colinburke/research/feii_template"; C = 299792.458
tags = sys.argv[1].split(","); titles = sys.argv[2].split("|"); outname = sys.argv[3]
SPECIES = [("fe_FeII", "Fe II", "#38a169", "-"), ("fe_TiII", "Ti II", "#805ad5", "-"), ("fe_CrII", "Cr II", "#b7791f", "-"), ("fe_FeIII", "Fe III", "#319795", "--")]
import os
SHOW_WINDOWS = os.environ.get("SHOW_WINDOWS", "1") == "1"
WINDOWS = [(2798.75, 4000.0), (4862.68, 4000.0), (4341.68, 3000.0), (4102.89, 3000.0), (4687.02, 3000.0), (4960.30, 800.0), (5008.24, 800.0)]
fig, axes = plt.subplots(3 * len(tags) - 1, 1, sharex=True, figsize=(15, 6.8 * len(tags)),
                         gridspec_kw={"height_ratios": ([4.0, 1.2, 0.35] * len(tags))[:-1], "hspace": 0.06})
for k, (tag, title) in enumerate(zip(tags, titles)):
    f = pickle.load(open(f"{D}/data/" + (tag if tag.startswith("fit") else f"fit4_{tag}") + ".pkl", "rb")); ax, axr = axes[3 * k], axes[3 * k + 1]
    w = f["w"]
    for a in (ax, axr):
        a.axvspan(3550, 3950, color="#fbd38d", alpha=0.35, zorder=0, label=("Balmer-edge window (never fitted)" if SHOW_WINDOWS else "masked (Balmer edge)") if a is ax else None)
        for i, (c0, dv) in enumerate(WINDOWS if SHOW_WINDOWS else []):
            a.axvspan(c0 * (1 - dv / C), c0 * (1 + dv / C), color="0.88", zorder=0, label="line windows (excluded from metal fit)" if (a is ax and i == 0) else None)
    ax.plot(w, f["y"], color=PLOT_COLORS["data"], lw=0.6, label="data", zorder=2, rasterized=True)
    ax.plot(w, f["model"], color=PLOT_COLORS["model"], lw=1.8, label="total model", zorder=6, rasterized=True)
    ax.plot(w, f["pl"], color=PLOT_COLORS["agn_disk"], lw=1.5, label="power law", zorder=5)
    if "fe_FeII" in f:
        for key, lab, col, ls in SPECIES:
            if key in f: ax.plot(w, f[key], color=col, lw=1.2, ls=ls, label=lab, zorder=5)
    else:
        ax.plot(w, f["fe"], color=PLOT_COLORS["feii"], lw=1.2, label="Fe II", zorder=5)
    ax.plot(w, f["bc"], color=PLOT_COLORS["balmer"], lw=1.2, label="Balmer continuum", zorder=5)
    ax.plot(w, f["mg"], color="#97266d", lw=1.4, label="Mg II", zorder=5)
    ax.plot(w, f["other"], color=PLOT_COLORS["agn_lines"], lw=1.0, label="other lines", zorder=4)
    ax.set_xlim(2150, 5950)
    ytop = 1.15 * float(np.nanpercentile(f["y"], 99.5)); ax.set_ylim(-0.04 * ytop, ytop)
    ax.set_title(f"{title}:  Mg II flux {f['mg_flux']:.0f}, FWHM {f['mg_fwhm']:.0f} km/s;  $\\chi^2/N$ = {f['chi2'] / f['n']:.2f}", fontsize=15, loc="left")
    r = (f["y"] - f["model"]) / f["sig"]
    axr.plot(w, r, color="gray", ls="dotted", lw=1.0); axr.axhline(0.0, color="k", ls="--", lw=0.8); axr.set_ylim(-8, 8)
    axr.set_ylabel(_STANDARDIZED_RESIDUAL_LABEL, fontsize=16)
    ax.set_ylabel(r"$f_{\lambda}$ (10$^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)", fontsize=16)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=10.5, ncol=2)
    for a in (ax, axr): style_axis(a)
for k in range(len(tags) - 1): axes[3 * k + 2].set_visible(False)
axes[-1].set_xlabel("Rest-frame wavelength (Å)", fontsize=20)
fig.savefig(f"{D}/figures/{outname}.pdf", bbox_inches="tight")
