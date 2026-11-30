"""Example plots of training fits: line model vs jaxsedfit's composite Fe II template (pass 1).

Usage: python tools/plot_examples.py <fit.pkl> [<fit.pkl> ...] --out training/figures

Per object: (1) data, line-model total, composite-template total and the continuum;
(2) the line model's metal species, broad lines and Balmer continuum, with the
composite's Fe II for comparison; (3) standardized residuals of both (25-pixel mean).
"""
import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jaxsedfit.plotting import PLOT_COLORS
from feii_template.plotting import use_style

ap = argparse.ArgumentParser()
ap.add_argument("fits", nargs="+")
ap.add_argument("--out", default="training/figures")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
use_style()
FLUX = r"$f_\lambda$ ($10^{-17}$ cgs, rest frame)"


def smooth(x, n=25):
    return np.convolve(x, np.ones(n) / n, mode="same")


for f in args.fits:
    d = pickle.load(open(f, "rb"))
    w, y, e, P = d["wave_rest"], d["flux"], d["err"], d["parts"]
    P1 = d["pass1"]["parts"]
    chi_line, chi_comp = d["chi2"] / d["n"], d["pass1"]["chi2"] / d["pass1"]["n"]
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw=dict(height_ratios=[3, 2.2, 1.2]))
    ax[0].plot(w, y, color=PLOT_COLORS["data"], lw=0.4, label="DESI")
    ax[0].plot(w, P1["total"], color=PLOT_COLORS["host"], lw=1.0, label=f"composite Fe II template ($\\chi^2/N$ = {chi_comp:.2f})")
    ax[0].plot(w, P["total"], color=PLOT_COLORS["model"], lw=1.0, label=f"line model ($\\chi^2/N$ = {chi_line:.2f})")
    ax[0].plot(w, P["power_law"] + P["host"], color=PLOT_COLORS["agn_disk"], lw=1.0, ls="--", label="power law + host")
    ax[0].set_ylabel(FLUX)
    ax[0].set_ylim(0, np.nanpercentile(y, 99.7) * 1.1)
    ax[0].legend(fontsize=8, ncol=2, loc="upper right")
    ax[0].set_title(f"{d['object_id']}, z = {d['z']:.3f}", fontsize=11)
    ax[1].plot(w, P1["feii_builtin"], color=PLOT_COLORS["host"], lw=1.0, ls="--", label="composite Fe II (pass 1)")
    ax[1].plot(w, P["fe_FeII"], color=PLOT_COLORS["feii"], lw=1.1, label="Fe II (line model)")
    for s, c in (("FeIII", "#d53f8c"), ("TiII", "#805ad5"), ("CrII", "#b7791f")):
        if f"fe_{s}" in P:
            ax[1].plot(w, P[f"fe_{s}"], color=c, lw=0.8, label=s.replace("II", " II").replace("Fe III", "Fe III"))
    ax[1].plot(w, P["balmer"], color=PLOT_COLORS["balmer"], lw=1.0, label="Balmer continuum")
    ax[1].plot(w, P["line_broad"] + P["line_narrow"], color=PLOT_COLORS["agn_lines"], lw=0.8, alpha=0.6,
               label="emission lines (incl. high-order Balmer)")
    top = max(np.nanmax(P["fe"]), np.nanmax(P1["feii_builtin"]), np.nanmax(P["balmer"]))
    ax[1].set_ylim(0, 1.6 * top)
    ax[1].set_ylabel(FLUX)
    ax[1].legend(fontsize=8, ncol=3, loc="upper right")
    for tot, col, lab in ((P1["total"], PLOT_COLORS["host"], "composite"), (P["total"], PLOT_COLORS["model"], "line model")):
        ax[2].plot(w, smooth((y - tot) / e), color=col, lw=0.9, label=lab)
    ax[2].axhline(0, color="0.5", lw=0.6)
    ax[2].set_ylim(-4, 4)
    ax[2].set_ylabel("(data − model) / σ\n(25-px mean)")
    ax[2].set_xlabel("Rest-frame wavelength (Å)")
    ax[2].legend(fontsize=8, ncol=2, loc="upper right")
    for a in ax:
        a.axvline(3647.05, color="0.7", lw=0.6, ls=":")
    fig.tight_layout()
    path = out / f"example_{Path(f).parent.name}_{d['object_id']}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(path)
