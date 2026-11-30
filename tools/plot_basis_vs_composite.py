"""Learned Fe II (training bases and learning fits) against jaxsedfit's built-in composite Fe II template.

Usage: python tools/plot_basis_vs_composite.py <round dir> [--ref <older round dir>] [--out DIR]

<round dir> holds training/basis/feii_basis_K*.npz and training/training_results.h5.
Writes basis_mean_vs_composite_<norm>.pdf, basis_components_K<K>.pdf and fits_vs_composite.pdf.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jaxsedfit.preload import _feii_band_mean, _load_vendored_feii_template, _normalize_feii_basis

from feii_template.plotting import use_style
from feii_template.training import STRONG_LINES_REST

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--ref", default=None)
ap.add_argument("--out", default="validation/round2_vs_composite")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
use_style()

cw, cf = _load_vendored_feii_template()
RANGES = ((1250, 2200), (2200, 3600), (3600, 5700), (5700, 7800))
NORMS = {"optical": (4434.0, 4684.0), "uv": (2200.0, 3090.0)}
COLORS = {3: "#2b6cb0", 4: "#c53030", 6: "#2f855a"}


def band_mean(w, f, lo, hi):
    k = (w > lo) & (w < hi)
    return float(np.mean(f[k])) if k.sum() > 5 else np.nan


def load_basis(path):
    z = np.load(path, allow_pickle=False)
    w, b, mw = _normalize_feii_basis(z["wave"], z["basis"], z["mean_weights"])  # as jaxsedfit scales the basis
    return w, b, mw, tuple(z["learned_range"])


def smooth(f, n=9):
    return np.convolve(f, np.ones(n) / n, mode="same")


def shade_lines(a, lo, hi):
    for name, lam in STRONG_LINES_REST.items():
        if lo < lam < hi:
            a.axvline(lam, color="0.75", lw=0.6, zorder=0)
            a.text(lam, 0.98, name, transform=a.get_xaxis_transform(), fontsize=6, rotation=90, va="top", ha="right",
                   color="0.45")


run = Path(args.run)
bases = {int(p.stem.split("K")[-1]): load_basis(p) for p in sorted((run / "training/basis").glob("feii_basis_K*.npz"))}
ref = None
if args.ref:
    p = Path(args.ref) / "training/basis/feii_basis_K4.npz"
    ref = load_basis(p) if p.exists() else None

# 1. Mean basis (each K at its mean weights) against the composite, normalized in two bands.
for norm, (nlo, nhi) in NORMS.items():
    fig, axes = plt.subplots(len(RANGES), 1, figsize=(11, 11))
    cs = 1.0 / band_mean(cw, cf, nlo, nhi)
    for a, (lo, hi) in zip(axes, RANGES):
        k = (cw > lo) & (cw < hi)
        a.plot(cw[k], cf[k] * cs, color="0.2", lw=0.9, label="composite template")
        ymax = np.nanmax(cf[k] * cs) if k.any() else 1.0
        if ref is not None:
            w, b, mw, lr = ref
            f = mw @ b
            f = f / band_mean(w, f, nlo, nhi)
            m = (w > max(lo, lr[0])) & (w < min(hi, lr[1]))
            a.plot(w[m], smooth(f)[m], color="0.6", lw=0.8, ls="--", label="round 1, K = 4")
        for K, (w, b, mw, lr) in bases.items():
            f = mw @ b
            f = f / band_mean(w, f, nlo, nhi)
            m = (w > max(lo, lr[0])) & (w < min(hi, lr[1]))
            a.plot(w[m], smooth(f)[m], color=COLORS.get(K, "k"), lw=0.9, label=f"round 2, K = {K}")
            if m.any():
                ymax = max(ymax, np.nanpercentile(smooth(f)[m], 99.5))
        a.set_xlim(lo, hi)
        a.set_ylim(0, 1.15 * ymax)
        shade_lines(a, lo, hi)
        a.set_ylabel(r"Fe II $f_\lambda$ (relative)")
    axes[0].legend(fontsize=7, ncol=3, loc="upper left")
    axes[0].set_title(f"Mean learned basis vs composite, both normalized to mean 1 over {nlo:.0f}-{nhi:.0f} Å",
                      fontsize=10)
    axes[-1].set_xlabel("Rest-frame wavelength (Å)")
    fig.tight_layout()
    fig.savefig(out / f"basis_mean_vs_composite_{norm}.pdf")
    plt.close(fig)

# 2. Each component of each basis, with the composite scaled to the component in 2200-3090 A.
for K, (w, b, mw, lr) in bases.items():
    fig, axes = plt.subplots(K, 1, figsize=(11, 1.9 * K + 1), sharex=True)
    m = (w > lr[0]) & (w < lr[1])
    for i, a in enumerate(np.atleast_1d(axes)):
        f = smooth(b[i])
        s = band_mean(w, f, *NORMS["uv"]) / band_mean(cw, cf, *NORMS["uv"])
        kc = (cw > lr[0]) & (cw < lr[1])
        a.plot(cw[kc], cf[kc] * s, color="0.6", lw=0.7, label="composite (scaled at 2200-3090 Å)")
        a.plot(w[m], f[m], color=COLORS.get(K, "k"), lw=0.8, label=f"component {i + 1}")
        top = np.nanpercentile(f[m], 99.5)
        a.set_ylim(0, 1.3 * max(top, np.nanpercentile(cf[kc] * s, 99.5)))
        pk = w[m][np.argmax(f[m])]
        a.text(0.995, 0.92, f"peak at {pk:.0f} Å, max {np.max(f[m]):.2g} (clipped)" if np.max(f[m]) > 1.3 * top
               else f"peak at {pk:.0f} Å", transform=a.transAxes, ha="right", va="top", fontsize=7)
        shade_lines(a, lr[0], lr[1])
        a.legend(fontsize=7, loc="upper left")
        a.set_ylabel(r"$f_\lambda$")
    np.atleast_1d(axes)[-1].set_xlabel("Rest-frame wavelength (Å)")
    fig.tight_layout()
    fig.savefig(out / f"basis_components_K{K}.pdf")
    plt.close(fig)

# 3. Learning fits: fitted metal spectrum vs the composite-template Fe II from pass 1 of the same object,
#    for the object at the median chi2/N of each slice and the worst one.
h5 = run / "training/training_results.h5"
with h5py.File(h5) as h:
    picks = []
    for sl in ("sliceA", "bridge", "sliceB", "sliceC", "sliceD"):
        if sl not in h:
            continue
        objs = [(k, h[sl][k].attrs["chi2_n"]) for k in h[sl] if k != "line_keys" and "composite_feii" in h[sl][k]]
        objs.sort(key=lambda x: x[1])
        picks.append((sl, objs[len(objs) // 2][0], "median"))
        if sl in ("bridge", "sliceB"):
            picks.append((sl, objs[-1][0], "worst"))
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.3 * len(picks) + 0.5))
    for a, (sl, k, tag) in zip(axes, picks):
        o = h[sl][k]
        w = o["wave_rest"][:]
        a.plot(w, smooth(o["flux"][:] - o["total"][:] + o["metals"][:], 15), color="0.82", lw=0.6,
               label="data - model + metals")
        a.plot(w, o["composite_feii"][:], color="0.2", lw=0.9, label=f"composite (pass 1, $\\chi^2/N$ = {o.attrs['pass1_chi2_n']:.2f})")
        a.plot(w, o["metals"][:], color="#c53030", lw=0.9, label=f"learned metals ($\\chi^2/N$ = {o.attrs['chi2_n']:.2f})")
        top = max(np.nanpercentile(o["metals"][:], 99.5), np.nanpercentile(o["composite_feii"][:], 99.5))
        a.set_ylim(-0.3 * top, 1.5 * top)
        a.set_xlim(w.min(), w.max())
        shade_lines(a, w.min(), w.max())
        a.text(0.005, 0.95, f"{sl}, {k} (z = {o.attrs['z']:.2f}, {tag} $\\chi^2/N$)", transform=a.transAxes,
               fontsize=7, va="top")
        a.legend(fontsize=6, loc="upper right")
        a.set_ylabel(r"$f_\lambda$")
    axes[-1].set_xlabel("Rest-frame wavelength (Å)")
    fig.tight_layout()
    fig.savefig(out / "fits_vs_composite.pdf")
    plt.close(fig)
print("wrote", sorted(str(p) for p in out.glob("*.pdf")))
