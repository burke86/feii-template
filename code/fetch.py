"""Fetch the two candidate DESI DR1 spectra (strong optical Fe II, high S/N, z ~ 0.65-0.70) from SPARCL."""
import sys, pickle, numpy as np
from sparcl.client import SparclClient
IDS = ["09d2a2d9-8871-11ef-b603-525400f334e1", "05d4e31e-870c-11ef-8c3b-525400f334e1"]
res = SparclClient().retrieve(uuid_list=IDS, include=["sparcl_id", "redshift", "flux", "wavelength", "ivar", "targetid"], dataset_list=["DESI-DR1"])
for r in res.records:
    s = dict(id=r["sparcl_id"], z=r["redshift"], targetid=r["targetid"], wave=np.asarray(r["wavelength"]), flux=np.asarray(r["flux"]), ivar=np.asarray(r["ivar"]))
    pickle.dump(s, open(f"{sys.argv[1]}/{s['id'][:8]}.pkl", "wb")); print(s["id"], s["targetid"], s["z"], len(s["wave"]))
