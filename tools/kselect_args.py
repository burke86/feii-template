"""Print basis_validate.py arguments for the K selection: held-out objects of every slice plus SDSS J014942.

Bridge: 6 of the 15 held-out objects spread in R_FeII. Slices A-D: all held-out objects except known BAL
quasars. Objects without a spectrum pickle are skipped.
"""
import json
import os

import numpy as np
from astropy.table import Table, vstack

P = "/Users/colinburke/research/feii_template/data"
KNOWN_BAL = {"b39633419142957282", "b39627694878497247"}
split = json.load(open("training/split.json"))
t = vstack([Table.read(f"{P}/bridge_sample.fits"), Table.read(f"{P}/bridge_sample2.fits")], metadata_conflicts="silent")
R = {f"b{int(r['TARGETID'])}": float(np.ravel(r["R_FEII"])[0]) for r in t}
held = sorted(split["bridge_held_out"], key=lambda o: R.get(o, 0.0))
objs = [held[i] for i in np.linspace(0, len(held) - 1, 6).round().astype(int)]
for sl in ("sliceA", "sliceB", "sliceC", "sliceD"):
    objs += [o for o in split.get(f"{sl}_held_out", []) if o not in KNOWN_BAL]
args = [f"{o}={P}/{o}.pkl" for o in dict.fromkeys(objs) if os.path.exists(f"{P}/{o}.pkl")]
args.append("SDSSJ014942=/Users/colinburke/research/jaxsedfit-balmerseries/pr-assets/sdss/J014942.50+001501.7.pkl:sdss")
print(" ".join(args))
