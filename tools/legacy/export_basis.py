"""Export a line-space NMF basis as the spectral Fe II basis file jaxsedfit reads.

Usage: python tools/export_basis.py <nmf_basis_K{K}.npz> <out.npz> [--fwhm 900] [--dv 25]

Each component's lines are rendered at the intrinsic FWHM (default 900 km/s, the
width convention of jaxsedfit's composite template) on a log-wavelength grid over
1150-9300 A. Outside the wavelength range the training fits covered, one extra
component carries jaxsedfit's composite template (zero inside that range, joined with
a 100 A cosine taper), so Fe II stays defined for any redshift. ``mean_weights`` are
the median per-object weights of the learned components, and the composite piece's
weight matches the mean learned spectrum at the coverage edges. The summed basis at
``mean_weights`` is normalized like jaxsedfit's composite (mean over
FEII_OPTICAL_BAND_A equal to FEII_OPTICAL_BAND_MEAN).

Output keys: wave (vacuum A), basis (K+1, n; f_lambda), mean_weights (K+1,),
component_names, learned_range (lo, hi), provenance.
"""
import argparse
import time

import numpy as np

from jaxsedfit.preload import FEII_OPTICAL_BAND_A, FEII_OPTICAL_BAND_MEAN, _load_vendored_feii_template

C_KMS = 299792.458

ap = argparse.ArgumentParser()
ap.add_argument("basis")
ap.add_argument("out")
ap.add_argument("--fwhm", type=float, default=900.0)
ap.add_argument("--dv", type=float, default=25.0)
ap.add_argument("--lo", type=float, default=1150.0)
ap.add_argument("--hi", type=float, default=9300.0)
args = ap.parse_args()
d = np.load(args.basis, allow_pickle=True)
keys = np.asarray(d["line_keys"]).astype(str)
H = np.asarray(d["H"], float)
wave_lines = np.array([float(k.split("|")[0]) for k in keys])
grid = np.exp(np.arange(np.log(args.lo), np.log(args.hi), args.dv / C_KMS))
sig = args.fwhm / 2.3548 / C_KMS


def render(intensity):
    out = np.zeros_like(grid)
    for w0, a in zip(wave_lines, intensity):
        if a <= 0:
            continue
        s = sig * w0
        j = np.abs(grid - w0) < 5 * s
        out[j] += a * np.exp(-0.5 * ((grid[j] - w0) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
    return out


learned = np.array([render(h) for h in H])
cov = np.asarray(d["coverage"], float) if "coverage" in d else np.array([[2250.0, 5850.0]])
lr = (float(cov[:, 0].min()), float(cov[:, 1].max()))
W = np.asarray(d["W"], float) if "W" in d else np.ones((1, H.shape[0]))
mean_w = np.median(W, axis=0)
mean_learned = mean_w @ learned

# Composite piece outside the learned range, tapered over 100 A at each edge.
cw, cf = _load_vendored_feii_template()
comp = np.interp(grid, cw, np.clip(cf, 0.0, None), left=0.0, right=0.0)
# 0 inside the learned range, 1 outside, cosine ramp over the 100 A just inside each edge.
outside =np.where(grid < lr[0] + 100.0, 1.0 - np.clip((grid - lr[0]) / 100.0, 0, 1), 0.0)
outside = np.maximum(outside, np.where(grid > lr[1] - 100.0, np.clip((grid - (lr[1] - 100.0)) / 100.0, 0, 1), 0.0))
outside = 0.5 - 0.5 * np.cos(np.pi * np.clip(outside, 0, 1))
comp_piece = comp * outside
# Weight of the composite piece: match the mean learned spectrum in 150 A just inside each edge.
inside = ((grid > lr[0]) & (grid < lr[0] + 150.0)) | ((grid < lr[1]) & (grid > lr[1] - 150.0))
w_comp = float(np.sum(mean_learned[inside]) / max(np.sum(comp[inside]), 1e-300))
basis = np.vstack([learned, comp_piece])
mean_weights = np.append(mean_w, w_comp)
# Put each component at its typical amplitude, so every mean weight is 1 and jaxsedfit's
# N(0, 1) prior on the shape logits lets each component vary by about a factor e around an
# equal share (with very unequal mean weights the prior would pin the small components).
basis = basis * mean_weights[:, None]
mean_weights = np.ones_like(mean_weights)
total = mean_weights @ basis
band = (grid > FEII_OPTICAL_BAND_A[0]) & (grid < FEII_OPTICAL_BAND_A[1])
scale = FEII_OPTICAL_BAND_MEAN / np.mean(total[band])
basis *= scale
names = np.array([f"nmf_{k + 1}" for k in range(H.shape[0])] + ["composite_outside_learned_range"])
prov = (f"feii_template masked NMF basis from {args.basis} (K={H.shape[0]}, fit objects: {len(np.atleast_1d(d['objs']))}); "
        f"Fe II + Fe III lines rendered at FWHM {args.fwhm:.0f} km/s; learned range {lr[0]:.0f}-{lr[1]:.0f} A, jaxsedfit "
        f"composite outside it; built {time.strftime('%Y-%m-%d %I:%M %p')}")
np.savez_compressed(args.out, wave=grid, basis=basis, mean_weights=mean_weights, component_names=names,
                    learned_range=np.array(lr), provenance=np.array(prov))
print(prov)
print("mean_weights", np.round(mean_weights, 4), "basis shape", basis.shape)
