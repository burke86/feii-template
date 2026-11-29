"""NMF of fitted metal-line intensities with the error measured in spectral space.

Port of the prototype's ``code/nmf_spectral.py``. Each object's per-line
intensities (window rules applied, 2250-5850 Å, normalized to its Fe II flux there)
form a row of X. The factorization X ≈ W H (W, H ≥ 0) minimizes ||(X - W H) R||²,
where R renders the lines onto a 25 km/s grid at a common FWHM (default 1500 km/s),
so blends that trade flux between neighbouring lines do not count as error. The
in-sample and 5-fold cross-validated relative errors are reported for each K, and
each basis is saved as ``nmf_basis_K<K>.npz`` (``line_keys``, ``H`` with each
component's Fe II flux normalized to 1), ready for template mode.

Inputs are package fit pickles (``FitResult.save``) or prototype fit pickles; both
carry ``line_keys`` and ``line_flux``.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp

C_KMS = 299792.458


def load_intensities(files, lo: float = 2250.0, hi: float = 5850.0):
    """Stack normalized line intensities of several fits on a common line-key set."""
    rows, objs, keys = [], [], None
    for f in files:
        d = pickle.load(open(f, "rb"))
        k = np.asarray(d["line_keys"]).astype(str)
        if keys is None:
            keys = k
        elif len(k) != len(keys) or np.any(k != keys):
            pos = {kk: i for i, kk in enumerate(k)}
            fl = np.asarray(d["line_flux"], float)
            d = dict(d)
            d["line_flux"] = np.array([fl[pos[kk]] if kk in pos else 0.0 for kk in keys])
        wave = np.array([float(x.split("|")[0]) for x in keys])
        spec = np.array([x.split("|")[1].split(":")[0] for x in keys])
        fl = np.asarray(d["line_flux"], float) * ((wave > lo) & (wave < hi))
        rows.append(fl / max(fl[spec == "FeII"].sum(), 1e-300))
        objs.append(str(d.get("object_id", Path(f).stem)))
    X = np.array(rows)
    wave = np.array([float(x.split("|")[0]) for x in keys])
    spec = np.array([x.split("|")[1].split(":")[0] for x in keys])
    return X, keys, wave, spec, objs


def render_operator(wave, fwhm: float = 1500.0, dv: float = 25.0, lo: float = 2200.0, hi: float = 5900.0):
    """Sparse matrix (lines x pixels) rendering unit lines with a Gaussian of FWHM ``fwhm`` km/s."""
    grid = np.exp(np.arange(np.log(lo), np.log(hi), dv / C_KMS))
    sig_pix = fwhm / 2.3548 / dv
    x = np.log(wave / grid[0]) / (dv / C_KMS)
    rows, cols, vals = [], [], []
    for i, xi in enumerate(x):
        j = np.arange(int(xi - 4 * sig_pix), int(xi + 4 * sig_pix) + 2)
        j = j[(j >= 0) & (j < len(grid))]
        if len(j) == 0:
            continue
        v = np.exp(-0.5 * ((j - xi) / sig_pix) ** 2)
        v /= v.sum()
        rows += [i] * len(j)
        cols += list(j)
        vals += list(v)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(wave), len(grid))), grid


def nmf_spectral_space(X, R, K: int, iters: int = 2000, restarts: int = 4, rng=None):
    """Multiplicative-update NMF minimizing ||(X - W H) R||²; returns (relative error, W, H)."""
    rng = rng or np.random.default_rng(2)
    G = (R @ R.T).tocsr()
    XG = X @ G
    best = None
    for _ in range(restarts):
        W = rng.random((X.shape[0], K)) + 0.1
        H = rng.random((K, X.shape[1])) * X.mean(0) + 1e-12
        for _ in range(iters):
            HG = (G @ H.T).T
            W *= (XG @ H.T) / (W @ (H @ HG.T) + 1e-30)
            H *= (W.T @ XG) / ((W.T @ W) @ HG + 1e-30)
        err = np.linalg.norm((X - W @ H) @ R) / np.linalg.norm(X @ R)
        if best is None or err < best[0]:
            best = (err, W, H)
    return best


def fit_weights(x, H, R, iters: int = 3000):
    """Non-negative weights of a fixed basis for one object (spectral-space loss)."""
    G = (R @ R.T).tocsr()
    xg = x @ G
    HG = (G @ H.T).T
    A = H @ HG.T
    b = xg @ H.T
    w = np.full(H.shape[0], 1.0 / H.shape[0])
    for _ in range(iters):
        w *= b / (A @ w + 1e-30)
    return w


def run(files, out_dir: str | Path, fwhm: float = 1500.0, k_max: int = 6, folds: int = 5, seed: int = 2) -> dict:
    """NMF for K = 1 ... ``k_max`` with cross-validation; save the bases; return the errors."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X, keys, wave, spec, objs = load_intensities(files)
    keep = X.max(0) > 1e-6 * X.max()
    X, kw, ks, kspec = X[:, keep], wave[keep], keys[keep], spec[keep]
    N = X.shape[0]
    R, _ = render_operator(kw, fwhm)
    print(f"{N} objects, {X.shape[1]} lines carrying flux; render FWHM {fwhm:.0f} km/s")
    split = np.array_split(rng.permutation(N), min(folds, N))
    res = {}
    for K in range(1, k_max + 1):
        err, W, H = nmf_spectral_space(X, R, K, rng=rng)
        cv = []
        for te in split:
            tr = np.setdiff1d(np.arange(N), te)
            if len(tr) < K:
                continue
            _, _, Ht = nmf_spectral_space(X[tr], R, K, iters=1200, restarts=2, rng=rng)
            for i in te:
                w = fit_weights(X[i], Ht, R)
                cv.append(np.linalg.norm((X[i] - w @ Ht) @ R) / np.linalg.norm(X[i] @ R))
        Hn = H / np.maximum(H[:, kspec == "FeII"].sum(1, keepdims=True), 1e-300)
        np.savez(out_dir / f"nmf_basis_K{K}.npz", line_keys=ks, H=Hn, fwhm_render=fwhm, objs=np.array(objs))
        res[K] = {"error": float(err), "cv_median": float(np.median(cv)) if cv else float("nan")}
        print(f"K={K}: spectral-space relative error in sample {err:.3f}, {len(split)}-fold CV median {res[K]['cv_median']:.3f}",
              flush=True)
    with open(out_dir / "nmf_summary.pkl", "wb") as fh:
        pickle.dump(dict(objs=objs, res=res, keys=ks), fh)
    return res
