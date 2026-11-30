"""Plot jaxsedfit fits with the composite Fe II template vs the K-component basis (tools/basis_validate.py output).

Usage: python tools/plot_basis_validate.py [--dir validation/jaxsedfit_basis]

Per object: (1) data and both total models; (2) Fe II of both fits, with the Balmer
continuum and lines of the basis fit; (3) standardized residuals of both (25-pixel
mean). Also writes summary_table.txt (chi2/N overall and in the UV Fe II, Balmer-edge
and optical Fe II windows).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jaxsedfit.plotting import PLOT_COLORS
from feii_template.plotting import use_style

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="validation/jaxsedfit_basis")
args = ap.parse_args()
root = Path(args.dir)
(root / "figures").mkdir(exist_ok=True)
use_style()
rows = [json.loads(l) for l in open(root / "summary.jsonl")]
S = {(r["name"], r["label"]): r for r in rows}
names = sorted({r["name"] for r in rows if (r["name"], "composite") in S and (r["name"], "basis") in S})


def flam(w_rest, z, mjy):
    """mJy -> 1e-17 erg s^-1 cm^-2 A^-1 (observed f_lambda, plotted against rest wavelength)."""
    w_obs = w_rest * (1 + z)
    return np.asarray(mjy) / (1.0e-17 * w_obs**2 / 2.99792458e18 / 1.0e-26)


def smooth(x, n=25):
    return np.convolve(x, np.ones(n) / n, mode="same")


lines = ["object | chi2/N composite -> basis | UV 2200-3500 | edge 3550-3950 | optical 4400-5500 | basis weights"]
for name in names:
    c, b = (np.load(root / f"fit_{name}_{lab}.npz") for lab in ("composite", "basis"))
    rc, rb = S[(name, "composite")], S[(name, "basis")]
    w, m, z = c["wave_rest"], c["mask"], float(c["z"])
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw=dict(height_ratios=[3, 2.2, 1.2]))
    ax[0].plot(w[m], flam(w, z, c["flux_mjy"])[m], color=PLOT_COLORS["data"], lw=0.4, label="data")
    ax[0].plot(w, flam(w, z, c["model"]), color=PLOT_COLORS["host"], lw=1.0, label=f"composite Fe II ($\\chi^2/N$ = {rc['chi2_n']:.2f})")
    ax[0].plot(w, flam(w, z, b["model"]), color=PLOT_COLORS["model"], lw=1.0, label=f"K = 3 basis ($\\chi^2/N$ = {rb['chi2_n']:.2f})")
    ax[0].plot(w, flam(w, z, b["disk"] + b["host"]), color=PLOT_COLORS["agn_disk"], lw=1.0, ls="--", label="power law + host (basis fit)")
    ax[0].set_ylim(0, np.nanpercentile(flam(w, z, c["flux_mjy"])[m], 99.7) * 1.1)
    ax[0].set_ylabel(r"$f_\lambda$ ($10^{-17}$ cgs)")
    ax[0].set_title(f"{name}, z = {z:.3f}", fontsize=11)
    ax[0].legend(fontsize=8, ncol=2, loc="upper right")
    ax[1].plot(w, flam(w, z, c["feii"]), color=PLOT_COLORS["host"], lw=1.0, ls="--", label="Fe II, composite fit")
    ax[1].plot(w, flam(w, z, b["feii"]), color=PLOT_COLORS["feii"], lw=1.1, label="Fe II, basis fit")
    ax[1].plot(w, flam(w, z, b["balmer"]), color=PLOT_COLORS["balmer"], lw=1.0, label="Balmer continuum + series (basis fit)")
    ax[1].plot(w, flam(w, z, b["lines"]), color=PLOT_COLORS["agn_lines"], lw=0.8, alpha=0.6, label="emission lines (basis fit)")
    top = max(np.nanmax(flam(w, z, c["feii"])), np.nanmax(flam(w, z, b["feii"])), np.nanmax(flam(w, z, b["balmer"])))
    ax[1].set_ylim(0, 1.6 * top)
    ax[1].set_ylabel(r"$f_\lambda$ ($10^{-17}$ cgs)")
    ax[1].legend(fontsize=8, ncol=2, loc="upper right")
    for fit, col, lab in ((c, PLOT_COLORS["host"], "composite"), (b, PLOT_COLORS["model"], "K = 3 basis")):
        r = np.where(m, (fit["flux_mjy"] - fit["model"]) / fit["err_mjy"], np.nan)
        ax[2].plot(w[m], smooth(r[m]), color=col, lw=0.9, label=lab)
    ax[2].axhline(0, color="0.5", lw=0.6)
    ax[2].set_ylim(-4, 4)
    ax[2].set_ylabel("(data − model) / σ\n(25-px mean)")
    ax[2].set_xlabel("Rest-frame wavelength (Å)")
    ax[2].legend(fontsize=8, ncol=2, loc="upper right")
    for a in ax:
        a.axvline(3647.05, color="0.7", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(root / "figures" / f"basis_vs_composite_{name}.pdf")
    plt.close(fig)
    f = lambda r, k: f"{r[k]:.2f}" if np.isfinite(r[k]) else "-"
    lines.append(f"{name} | {rc['chi2_n']:.2f} -> {rb['chi2_n']:.2f} | {f(rc, 'uv_2200_3500')} -> {f(rb, 'uv_2200_3500')} | "
                 f"{f(rc, 'edge_3550_3950')} -> {f(rb, 'edge_3550_3950')} | {f(rc, 'opt_4400_5500')} -> {f(rb, 'opt_4400_5500')} | "
                 f"{rb.get('basis_weights')}")
(root / "summary_table.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
