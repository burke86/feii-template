import sys, pickle, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
plt.style.use("/Users/colinburke/research/jaxsedfit-xlapool/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
sid = sys.argv[1]; D = "/Users/colinburke/research/feii_template"
MODELS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["lines", "bg92", "bv08"]
fits = {m: pickle.load(open(f"{D}/data/fit_{sid}_{m}.pkl", "rb")) for m in MODELS}
col = {"lines": "C1", "terms_mult": "C3", "bg92": "C0", "bg92_v2": "C0", "bv08": "C2", "B_metals": "C3", "A_feii_hot": "C1"}
lab = {"lines": "Kurucz, Boltzmann baseline", "terms_mult": "Kurucz Fe II line model", "bg92": "BG92 + UV (jaxqsofit)", "bg92_v2": "BG92 + UV (jaxqsofit)", "bv08": "BV08 (jaxsedfit)", "B_metals": "Line model: Fe II + Ti II + Cr II + Fe III", "A_feii_hot": "Line model: Fe II only"}
ranges = [(2200, 3550), (3950, 5900)]
fig, ax = plt.subplots(4, 1, figsize=(12, 11), gridspec_kw=dict(height_ratios=[3, 1.3, 3, 1.3]))
for k, (lo, hi) in enumerate(ranges):
    a, r = ax[2 * k], ax[2 * k + 1]
    f0 = fits[MODELS[0]]; mm = (f0["w"] > lo) & (f0["w"] < hi)
    a.plot(f0["w"][mm], f0["y"][mm], color="0.6", lw=0.5, label="DESI")
    for m, f in fits.items():
        a.plot(f["w"][mm], f["model"][mm], color=col[m], lw=0.8, label=f"{lab[m]} (chi2/n {f['chi2']/f['n']:.2f})")
        a.plot(f["w"][mm], f["fe"][mm], color=col[m], lw=0.8, ls="--")
        rr = (f["y"] - f["model"]) / f["sig"]
        r.plot(f["w"][mm], np.convolve(rr[mm], np.ones(15) / 15, "same"), color=col[m], lw=0.8)
    a.set_xlim(lo, hi); r.set_xlim(lo, hi); r.axhline(0, color="k", lw=0.5); r.set_ylim(-4, 4)
    a.set_ylabel(r"$f_\lambda$ (10$^{-17}$ cgs Å$^{-1}$)"); r.set_ylabel("Resid. (σ)")
ax[0].legend(fontsize=8, ncol=2); ax[3].set_xlabel("Rest wavelength (Å)")
fig.savefig(f"{D}/figures/fit_{sid}_{sys.argv[3] if len(sys.argv) > 3 else 'compare'}.pdf")
