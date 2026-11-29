"""First look at the dimensionality of the fitted metal line patterns across the bridge sample.

Inputs: per-object line intensities from the batch fits (fitopt_line4_*, or the retry fitopt_line4r_* when better),
normalized to each object's total Fe II flux, on the shared pruned line list. Failed fits (χ² worse than BG92) are
excluded. Outputs: log-space PCA spectrum, NMF reconstruction error vs K (in-sample and leave-one-out), rendered
components and per-object weights vs R_FeII and H-beta FWHM.
"""
import glob, os, pickle, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
D = "/Users/colinburke/research/feii_template"; C = 299792.458
objs, X, meta, keys = [], [], [], None
for f in sorted(glob.glob(f"{D}/data/fitopt_line4_*.pkl")):
    o = f.split("line4_")[1][:-4]
    if os.path.exists(f"{D}/data/fitopt_line4r_{o}.pkl"):
        a, b = pickle.load(open(f, "rb")), pickle.load(open(f"{D}/data/fitopt_line4r_{o}.pkl", "rb"))
        L = b if b["chi2"] < a["chi2"] else a
    else:
        L = pickle.load(open(f, "rb"))
    G = pickle.load(open(f"{D}/data/fitopt_bg92_{o}.pkl", "rb"))
    if os.path.exists(f"{D}/data/fitopt_lf4_{o}.pkl"):  # model-consistent per-line intensities (window rules applied)
        L = dict(L); L["line_flux"] = pickle.load(open(f"{D}/data/fitopt_lf4_{o}.pkl", "rb"))["line_flux"]
    else:
        print("no model-consistent intensities yet, skipping:", o); continue
    if L["chi2"] / L["n"] > G["chi2"] / G["n"]: print("excluded (worse than BG92):", o); continue
    if keys is None: keys = L["line_keys"]
    assert np.array_equal(keys, L["line_keys"]), "line lists differ"
    s = pickle.load(open(f"{D}/data/{o}.pkl", "rb"))
    fl = np.asarray(L["line_flux"], float); wv = np.array([float(k.split("|")[0]) for k in keys])
    fl = fl * ((wv > 2250) & (wv < 5850))  # only lines inside the fitted range (outside lines are unconstrained)
    fe = np.array([k.split("|")[1].startswith("FeII:") for k in keys])
    X.append(fl / fl[fe].sum()); objs.append(o); meta.append((s.get("R_FEII", 1.32), s.get("FWHM_HB", 1900.0)))
X = np.array(X); meta = np.array(meta); N, Lnum = X.shape
wave = np.array([float(k.split("|")[0]) for k in keys]); spec = np.array([k.split("|")[1].split(":")[0] for k in keys])
print(f"{N} objects, {Lnum} lines")

# 1. log-space PCA on lines that carry flux
sig = X.mean(0) > 1e-5
Y = np.log10(X[:, sig] + 1e-6); Y = Y - Y.mean(0)
sv = np.linalg.svd(Y, compute_uv=False); ev = sv ** 2 / np.sum(sv ** 2)
print("log-space PCA explained variance (first 6):", np.round(ev[:6], 3), "cumulative:", np.round(np.cumsum(ev)[:6], 3))

# 2. NMF with multiplicative updates (Frobenius); several restarts
rng = np.random.default_rng(1)
def nmf(X, K, iters=3000, restarts=5):
    best = None
    for r in range(restarts):
        W = rng.random((X.shape[0], K)) + 0.1; H = rng.random((K, X.shape[1])) * X.mean(0) + 1e-9
        for _ in range(iters):
            H *= (W.T @ X) / (W.T @ W @ H + 1e-30); W *= (X @ H.T) / (W @ H @ H.T + 1e-30)
        err = np.linalg.norm(X - W @ H) / np.linalg.norm(X)
        if best is None or err < best[0]: best = (err, W, H)
    return best
def nnls_weights(x, H, iters=3000):
    w = np.full(H.shape[0], x.sum() / H.sum(1).mean())
    for _ in range(iters): w *= (H @ x) / (H @ H.T @ w + 1e-30)
    return w
res = {}
for K in range(1, 6):
    err, W, H = nmf(X, K)
    loo = []
    for i in range(N):  # leave one out: learn on the others, fit weights to the held-out object
        _, _, Hi = nmf(np.delete(X, i, 0), K, iters=1500, restarts=2)
        wi = nnls_weights(X[i], Hi); loo.append(np.linalg.norm(X[i] - wi @ Hi) / np.linalg.norm(X[i]))
    res[K] = (err, np.median(loo), W, H)
    print(f"NMF K={K}: in-sample relative error {err:.3f}, leave-one-out median {np.median(loo):.3f}")
pickle.dump(dict(objs=objs, meta=meta, keys=keys, X=X, res=res, ev=ev), open(f"{D}/data/nmf_explore.pkl", "wb"))

# 3. render components (FWHM 1500 km/s) and weights vs EV1
grid = np.exp(np.arange(np.log(2150), np.log(6050), 25 / C))
def render(h, fwhm=1500.0):
    g = np.zeros(len(grid)); x = np.log(wave / grid[0]) / (25 / C); i0 = np.floor(x).astype(int); fr = x - i0; ok = (i0 >= 0) & (i0 < len(grid) - 1)
    np.add.at(g, i0[ok], h[ok] * (1 - fr[ok])); np.add.at(g, i0[ok] + 1, h[ok] * fr[ok]); g /= grid * 25 / C
    k = np.arange(-400, 401) * 25.0; ker = np.exp(-0.5 * (k / (fwhm / 2.3548)) ** 2); return np.convolve(g, ker / ker.sum(), "same")
Kshow = 3; err, loo, W, H = res[Kshow]
norm = H[:, spec == "FeII"].sum(1); H = H / norm[:, None]; W = W * norm[None, :]
fig, ax = plt.subplots(Kshow + 1, 1, figsize=(14, 3 * (Kshow + 1)), sharex=True)
for k in range(Kshow):
    for sp_, col in (("FeII", "#38a169"), ("TiII", "#805ad5"), ("CrII", "#b7791f"), ("FeIII", "#319795")):
        ax[k].plot(grid, render(H[k] * (spec == sp_)), color=col, lw=1, label=sp_)
    ax[k].set_ylabel(f"component {k + 1}"); ax[k].legend(fontsize=8, ncol=4)
ax[-1].plot(grid, render(X.mean(0)), color="k", lw=1, label="sample mean"); ax[-1].legend(fontsize=8); ax[-1].set_xlabel("Rest-frame wavelength (Å)")
fig.savefig(f"{D}/figures/nmf_components_K{Kshow}.pdf", bbox_inches="tight")
fr = W / W.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].plot(range(1, len(ev) + 1)[:10], np.cumsum(ev)[:10], "o-"); ax[0].set_xlabel("PCA components (log space)"); ax[0].set_ylabel("Cumulative explained variance")
Ks = sorted(res); ax[1].plot(Ks, [res[k][0] for k in Ks], "o-", label="in sample"); ax[1].plot(Ks, [res[k][1] for k in Ks], "s--", label="leave one out")
ax[1].set_xlabel("NMF components K"); ax[1].set_ylabel("Relative reconstruction error"); ax[1].legend()
for k in range(Kshow): ax[2].scatter(meta[:, 0], fr[:, k], s=25, label=f"component {k + 1}")
ax[2].set_xlabel(r"$R_{\rm FeII}$"); ax[2].set_ylabel("Weight fraction"); ax[2].legend(fontsize=8)
fig.savefig(f"{D}/figures/nmf_dimensionality.pdf", bbox_inches="tight")
print("weight fractions vs R_FeII, Spearman-like rank correlations:", [round(float(np.corrcoef(np.argsort(np.argsort(meta[:, 0])), np.argsort(np.argsort(fr[:, k])))[0, 1]), 2) for k in range(Kshow)])
