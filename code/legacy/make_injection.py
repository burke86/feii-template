"""Build a synthetic spectrum from a fit2 decomposition: model + (mg_scale - 1) * Mg II + Gaussian noise at the data errors."""
import sys, os, pickle, numpy as np
D = "/Users/colinburke/research/feii_template"
src, mg_scale, seed, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
f = pickle.load(open(f"{D}/data/fit{os.environ.get("SRCVER","2")}_{src}.pkl", "rb")); z = f["z"]
rng = np.random.default_rng(seed)
y = f["model"] + (mg_scale - 1.0) * f["mg"] + rng.normal(0, f["sig"])
pickle.dump(dict(wave=f["w"] * (1 + z), flux=y / (1 + z), ivar=((1 + z) / f["sig"]) ** 2, z=z, synthetic=True,
                 truth=dict(mg_flux=mg_scale * f["mg_flux"], mg_fwhm=f["mg_fwhm"], fe_under_mg=f["fe_under_mg"], src=src, mg_scale=mg_scale)),
            open(f"{D}/data/{out}.pkl", "wb"))
