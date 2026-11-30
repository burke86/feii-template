"""Spectral-space masked NMF basis for jaxsedfit (the alternative to the line-space basis).

Usage: python tools/build_spectral_basis.py <out.npz> --k 3 [--fits FILE ...] [--fwhm 900] [--dv 25]

Each training fit's metal line intensities (window rules applied; by default Fe II,
Fe III, Ti II and Cr II, all treated as "Fe II" by jaxsedfit) are rendered
at a common intrinsic FWHM (default 900 km/s) on a log-wavelength grid over
1150-9300 A, masked outside the fit's rest coverage (shrunk by 3000 km/s per end) and
normalized by its Fe II flux in 2250-5100 A. NMF then factorizes these spectra
directly (V ~ W H with weights M = coverage masks), so weak-line floors survive as
part of the components. The output has the same keys as tools/export_basis.py:
the K spectra (zero outside the learned range, with a 100 A cosine taper at its edges;
no template enters), mean_weights (all 1, each component scaled to its median weight),
and the summed basis normalized to jaxsedfit's Fe II amplitude convention (mean over
FEII_OPTICAL_BAND_A equal to FEII_OPTICAL_BAND_MEAN).
"""
import argparse
import time

import numpy as np

from feii_template import nmf
from jaxsedfit.preload import FEII_OPTICAL_BAND_A, FEII_OPTICAL_BAND_MEAN

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--fits", nargs="+", required=True)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--fwhm", type=float, default=900.0)
ap.add_argument("--dv", type=float, default=25.0)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--restarts", type=int, default=3)
ap.add_argument("--species", nargs="+", default=["FeII", "FeIII", "TiII", "CrII"],
                help="metal species summed into the basis (all are 'Fe II' for jaxsedfit)")
args = ap.parse_args()

X, keys, wave, spec, cov, objs = nmf.load_intensities_masked(args.fits, species=tuple(args.species))
keep = X.max(0) > 1e-6 * X.max()
X, kw = X[:, keep], wave[keep]
R, grid = nmf.render_operator(kw, args.fwhm, dv=args.dv, lo=1150.0, hi=9300.0)
dlam = grid * (args.dv / nmf.C_KMS)
V = np.asarray((R.T @ X.T).T) / dlam  # line flux per pixel -> flux density
M = np.array([(grid > lo) & (grid < hi) for lo, hi in cov], dtype=float)
MV = M * V
rng = np.random.default_rng(2)
best = None
t0 = time.time()
for _ in range(args.restarts):
    W = rng.random((V.shape[0], args.k)) + 0.1
    H = rng.random((args.k, V.shape[1])) * (MV.sum(0) / np.maximum(M.sum(0), 1))[None, :] + 1e-12
    for _ in range(args.iters):
        W *= (MV @ H.T) / ((M * (W @ H)) @ H.T + 1e-30)
        H *= (W.T @ MV) / (W.T @ (M * (W @ H)) + 1e-30)
    err = np.linalg.norm(M * (V - W @ H)) / np.linalg.norm(MV)
    if best is None or err < best[0]:
        best = (err, W.copy(), H.copy())
err, W, H = best
print(f"spectral NMF K={args.k}: {len(objs)} fits, relative error {err:.3f} ({time.time() - t0:.0f} s)", flush=True)

lr = (float(cov[:, 0].min()), float(cov[:, 1].max()))
# No template enters the basis: outside the learned range the basis is zero, reached by a
# 100 A cosine taper just inside each edge.
taper = np.clip(np.minimum(grid - lr[0], lr[1] - grid) / 100.0, 0.0, 1.0)
H = H * (0.5 - 0.5 * np.cos(np.pi * taper))
scale_h = np.maximum(H.sum(1, keepdims=True), 1e-300)
H, W = H / scale_h, W * scale_h.T
basis = H
mean_weights = np.median(W, axis=0)
# Put each component at its typical amplitude, so every mean weight is 1 and jaxsedfit's
# N(0, 1) prior on the shape logits lets each component vary by about a factor e around an
# equal share (with very unequal mean weights the prior would pin the small components).
basis = basis * mean_weights[:, None]
mean_weights = np.ones_like(mean_weights)
band = (grid > FEII_OPTICAL_BAND_A[0]) & (grid < FEII_OPTICAL_BAND_A[1])
basis *= FEII_OPTICAL_BAND_MEAN / np.mean((mean_weights @ basis)[band])
names = np.array([f"nmf_spectral_{k + 1}" for k in range(args.k)])
prov = (f"feii_template spectral-space masked NMF (K={args.k}, {len(objs)} fits, relative error {err:.3f}); "
        f"{' + '.join(args.species)} (all called Fe II in jaxsedfit) rendered at FWHM {args.fwhm:.0f} km/s; learned range {lr[0]:.0f}-{lr[1]:.0f} A, zero outside it (no template); "
        f"built {time.strftime('%Y-%m-%d %I:%M %p')}")
np.savez_compressed(args.out, wave=grid, basis=basis, mean_weights=mean_weights, component_names=names,
                    learned_range=np.array(lr), provenance=np.array(prov), W=W, objs=np.array(objs))
print(prov)
print("mean_weights", np.round(mean_weights, 4))
