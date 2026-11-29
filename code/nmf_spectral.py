"""NMF of the fitted metal line intensities with the error measured in spectral space.

Each object's per-line intensities (run-5 fits, window rules applied, 2250-5850 A, normalized to its total Fe II
flux there) are factorized as X ≈ W H with W, H ≥ 0, but the loss is ||(X - W H) R||² where R renders lines onto a
25 km/s grid at a common FWHM (default 1500 km/s). Blends that trade flux between neighboring lines therefore do
not count as error. Reports in-sample and 5-fold cross-validated relative error vs K, saves line-space bases
(data/nmf_basis_K{K}.npz) and figures.  Usage: nmf_spectral.py [FWHM_kms]
"""
import glob, os, sys, pickle, numpy as np, scipy.sparse as sp, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
D = "/Users/colinburke/research/feii_template"; C = 299792.458; FWHM = float(sys.argv[1]) if len(sys.argv) > 1 else 1500.0
rng = np.random.default_rng(2)
objs, X, meta, keys = [], [], [], None
for f in sorted(glob.glob(f"{D}/data/fitopt_line5_*.pkl")):
    o = f.split("line5_")[1][:-4]; L = pickle.load(open(f, "rb")); G = pickle.load(open(f"{D}/data/fitopt_bg92_{o}.pkl", "rb"))
    if L["chi2"] / L["n"] > G["chi2"] / G["n"]: continue
    if keys is None: keys = L["line_keys"]; wave = np.array([float(k.split("|")[0]) for k in keys]); spec = np.array([k.split("|")[1].split(":")[0] for k in keys])
    fl = np.asarray(L["line_flux"], float) * ((wave > 2250) & (wave < 5850)); fe = spec == "FeII"
    s = pickle.load(open(f"{D}/data/{o}.pkl", "rb"))
    X.append(fl / fl[fe].sum()); objs.append(o); meta.append((s.get("R_FEII", 1.32), s.get("FWHM_HB", 1900.0)))
X = np.array(X); meta = np.array(meta)
keep = X.max(0) > 1e-6 * X.max(); X = X[:, keep]; kw, ks, kspec = wave[keep], keys[keep], spec[keep]
N, M = X.shape; print(f"{N} objects, {M} lines carrying flux; render FWHM {FWHM:.0f} km/s")
# sparse render operator R (lines x pixels)
grid = np.exp(np.arange(np.log(2200.0), np.log(5900.0), 25.0 / C)); sig_pix = FWHM / 2.3548 / 25.0
x = np.log(kw / grid[0]) / (25.0 / C); rows, cols, vals = [], [], []
for i, xi in enumerate(x):
    j = np.arange(int(xi - 4 * sig_pix), int(xi + 4 * sig_pix) + 2); j = j[(j >= 0) & (j < len(grid))]
    v = np.exp(-0.5 * ((j - xi) / sig_pix) ** 2); v /= v.sum(); rows += [i] * len(j); cols += list(j); vals += list(v)
R = sp.csr_matrix((vals, (rows, cols)), shape=(M, len(grid))); Gm = (R @ R.T).tocsr()
def nmf(Xs, K, iters=2000, restarts=4):
    best = None; XG = Xs @ Gm
    for _ in range(restarts):
        W = rng.random((Xs.shape[0], K)) + 0.1; H = rng.random((K, Xs.shape[1])) * Xs.mean(0) + 1e-12
        for _ in range(iters):
            HG = (Gm @ H.T).T
            W *= (XG @ H.T) / (W @ (H @ HG.T) + 1e-30)
            H *= (W.T @ XG) / ((W.T @ W) @ HG + 1e-30)
        err = np.linalg.norm((Xs - W @ H) @ R) / np.linalg.norm(Xs @ R)
        if best is None or err < best[0]: best = (err, W, H)
    return best
def fit_w(x_, H, iters=3000):
    xg = x_ @ Gm; HG = (Gm @ H.T).T; A = H @ HG.T; b = xg @ H.T; w = np.full(H.shape[0], 1.0 / H.shape[0])
    for _ in range(iters): w *= b / (A @ w + 1e-30)
    return w
folds = np.array_split(rng.permutation(N), 5); res = {}
for K in range(1, 7):
    err, W, H = nmf(X, K); cv = []
    for te in folds:
        tr = np.setdiff1d(np.arange(N), te); _, _, Ht = nmf(X[tr], K, iters=1200, restarts=2)
        for i in te: w = fit_w(X[i], Ht); cv.append(np.linalg.norm((X[i] - w @ Ht) @ R) / np.linalg.norm(X[i] @ R))
    res[K] = (err, float(np.median(cv)), W, H)
    Hn = H / H[:, kspec == "FeII"].sum(1, keepdims=True)
    np.savez(f"{D}/data/nmf_basis_K{K}.npz", line_keys=ks, H=Hn, fwhm_render=FWHM, objs=np.array(objs))
    print(f"K={K}: spectral-space relative error in sample {err:.3f}, 5-fold CV median {np.median(cv):.3f}", flush=True)
pickle.dump(dict(objs=objs, meta=meta, res=res, keys=ks), open(f"{D}/data/nmf_spectral.pkl", "wb"))
Kshow = int(os.environ.get("KSHOW", "3")); err, cvm, W, H = res[Kshow]; nrm = H[:, kspec == "FeII"].sum(1); H = H / nrm[:, None]; W = W * nrm
fig, ax = plt.subplots(Kshow, 1, figsize=(14, 2.8 * Kshow), sharex=True)
for k in range(Kshow):
    for s_, col in (("FeII", "#38a169"), ("TiII", "#805ad5"), ("CrII", "#b7791f"), ("FeIII", "#319795")):
        ax[k].plot(grid, (H[k] * (kspec == s_)) @ R, color=col, lw=1, label=s_)
    ax[k].set_ylabel(f"Component {k + 1}"); ax[k].legend(fontsize=8, ncol=4)
ax[-1].set_xlabel("Rest-frame wavelength (Å)"); fig.savefig(f"{D}/figures/nmf_spectral_components_K{Kshow}.pdf", bbox_inches="tight")
fr = W / W.sum(1, keepdims=True); fig, ax = plt.subplots(1, 3, figsize=(16, 4.5)); Ks = sorted(res)
ax[0].plot(Ks, [res[k][0] for k in Ks], "o-", label="in sample"); ax[0].plot(Ks, [res[k][1] for k in Ks], "s--", label="5-fold cross-validated")
ax[0].set_xlabel("NMF components K"); ax[0].set_ylabel("Relative error (spectral space)"); ax[0].legend()
for k in range(Kshow):
    ax[1].scatter(meta[:, 0], fr[:, k], s=18, label=f"component {k + 1}"); ax[2].scatter(meta[:, 1], fr[:, k], s=18)
ax[1].set_xlabel(r"$R_{\rm FeII}$"); ax[1].set_ylabel("Weight fraction"); ax[1].legend(fontsize=8)
ax[2].set_xscale("log"); ax[2].set_xlabel(r"Broad H$\beta$ FWHM (km s$^{-1}$)"); ax[2].set_ylabel("Weight fraction")
fig.savefig(f"{D}/figures/nmf_spectral_dimensionality.pdf", bbox_inches="tight")
