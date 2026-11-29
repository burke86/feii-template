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


# ---- masked NMF across redshift slices -----------------------------------------------------------

def load_intensities_masked(files, norm_band=(2250.0, 5100.0), species=("FeII", "FeIII"), edge_kms: float = 3000.0):
    """Line intensities of fits with different rest coverage, on the union of their line keys.

    Each row is one fit's per-line intensities (window rules applied), restricted to
    ``species`` and to lines inside the fit's rest coverage shrunk by ``edge_kms`` at
    each end (lines outside are unconstrained by that spectrum). Rows are normalized by
    their Fe II flux inside ``norm_band``, which every redshift slice observes. Returns
    (X, keys, wave, spec, coverage, objs) with ``coverage`` the (lo, hi) per row.
    """
    data = [pickle.load(open(f, "rb")) for f in files]
    all_keys = sorted({str(k) for d in data for k in np.asarray(d["line_keys"]).astype(str)
                       if str(k).split("|")[1].split(":")[0] in species},
                      key=lambda k: float(k.split("|")[0]))
    pos = {k: i for i, k in enumerate(all_keys)}
    wave = np.array([float(k.split("|")[0]) for k in all_keys])
    spec = np.array([k.split("|")[1].split(":")[0] for k in all_keys])
    rows, cov, objs = [], [], []
    for f, d in zip(files, data):
        w = np.asarray(d.get("wave_rest", d.get("w")), float)
        lo, hi = float(w.min()) * (1 + edge_kms / C_KMS), float(w.max()) * (1 - edge_kms / C_KMS)
        x = np.zeros(len(all_keys))
        for k, fl in zip(np.asarray(d["line_keys"]).astype(str), np.asarray(d["line_flux"], float)):
            if k in pos:
                x[pos[k]] = fl
        x *= (wave > lo) & (wave < hi)
        band = (wave > norm_band[0]) & (wave < norm_band[1]) & (spec == "FeII")
        rows.append(x / max(x[band].sum(), 1e-300))
        cov.append((lo, hi))
        objs.append(str(d.get("object_id", Path(f).stem)))
    return np.array(rows), np.array(all_keys), wave, spec, np.array(cov), objs


def nmf_masked(X, R, grid, coverage, K: int, iters: int = 1500, restarts: int = 3, rng=None, H0=None):
    """NMF X ~ W H minimizing sum_i || m_i * (x_i - w_i H) R ||^2, with m_i the pixels inside row i's coverage.

    Multiplicative updates in pixel space (Y = X R, B = H R). Returns
    (relative error, W, H). With ``H0`` the basis is fixed and only W is fitted.
    """
    rng = rng or np.random.default_rng(2)
    Y = np.asarray((R.T @ X.T).T)  # N x P
    M = np.array([(grid > lo) & (grid < hi) for lo, hi in coverage], dtype=float)
    MY = M * Y
    RT = R.T.tocsr()
    best = None
    for _ in range(1 if H0 is not None else restarts):
        W = rng.random((X.shape[0], K)) + 0.1
        H = np.array(H0, float) if H0 is not None else rng.random((K, X.shape[1])) * X.mean(0) + 1e-12
        for _ in range(iters):
            B = np.asarray((R.T @ H.T).T)  # K x P
            WB = W @ B
            W *= (MY @ B.T) / ((M * WB) @ B.T + 1e-30)
            if H0 is None:
                WB = W @ B
                num = np.asarray((RT.T @ (W.T @ MY).T).T)
                den = np.asarray((RT.T @ (W.T @ (M * WB)).T).T)
                H *= num / (den + 1e-30)
        B = np.asarray((R.T @ H.T).T)
        err = np.linalg.norm(M * (Y - W @ B)) / np.linalg.norm(MY)
        if best is None or err < best[0]:
            best = (err, W, H)
    return best


def run_masked(files, out_dir: str | Path, fwhm: float = 1500.0, k_values=(1, 2, 3, 4, 5, 6), folds: int = 5,
               seed: int = 2, lo: float = 1150.0, hi: float = 9300.0) -> dict:
    """Masked NMF for several K with cross-validation; save line-space bases; return errors."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X, keys, wave, spec, cov, objs = load_intensities_masked(files)
    keep = X.max(0) > 1e-6 * X.max()
    X, kw, ks, kspec = X[:, keep], wave[keep], keys[keep], spec[keep]
    N = X.shape[0]
    R, grid = render_operator(kw, fwhm, lo=lo, hi=hi)
    print(f"{N} objects, {X.shape[1]} lines carrying flux, coverage {cov[:, 0].min():.0f}-{cov[:, 1].max():.0f} A; "
          f"render FWHM {fwhm:.0f} km/s", flush=True)
    split = np.array_split(rng.permutation(N), min(folds, N))
    res = {}
    for K in k_values:
        err, W, H = nmf_masked(X, R, grid, cov, K, rng=rng)
        cv = []
        for te in split:
            tr = np.setdiff1d(np.arange(N), te)
            if len(tr) < K:
                continue
            _, _, Ht = nmf_masked(X[tr], R, grid, cov[tr], K, iters=800, restarts=2, rng=rng)
            e_te, _, _ = nmf_masked(X[te], R, grid, cov[te], K, iters=1500, H0=Ht)
            cv.append(e_te)
        norm = np.maximum(H[:, kspec == "FeII"].sum(1, keepdims=True), 1e-300)
        Hn = H / norm
        Wn = W * norm.T
        np.savez(out_dir / f"nmf_basis_K{K}.npz", line_keys=ks, H=Hn, fwhm_render=fwhm, objs=np.array(objs),
                 W=Wn, coverage=cov)
        res[K] = {"error": float(err), "cv_median": float(np.median(cv)) if cv else float("nan")}
        print(f"K={K}: masked relative error in sample {err:.3f}, {len(split)}-fold CV (per fold) median "
              f"{res[K]['cv_median']:.3f}", flush=True)
    with open(out_dir / "nmf_summary.pkl", "wb") as fh:
        pickle.dump(dict(objs=objs, res=res, keys=ks, coverage=cov), fh)
    return res
