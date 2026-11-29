"""Download the bridge-sample DESI DR1 spectra from SPARCL (matching survey/program), save one pickle per object."""
import sys, pickle, numpy as np
from astropy.table import Table
from sparcl.client import SparclClient
D = "/Users/colinburke/research/feii_template"
s = Table.read(f"{D}/data/" + (sys.argv[1] if len(sys.argv) > 1 else "bridge_sample.fits")); c = SparclClient()
tids = [int(x) for x in s["TARGETID"]]
found = c.find(outfields=["sparcl_id", "targetid", "survey", "redshift"], constraints={"data_release": ["DESI-DR1"], "targetid": tids}, limit=1000)
recs = found.records; print(len(recs), "SPARCL records for", len(tids), "targets")
want = {}
for row in s:
    m = [r for r in recs if int(r["targetid"]) == int(row["TARGETID"]) and r.get("survey") == row["SURVEY"]]
    if not m: m = [r for r in recs if int(r["targetid"]) == int(row["TARGETID"])]
    if m: want[m[0]["sparcl_id"]] = row
res = c.retrieve(uuid_list=list(want), include=["sparcl_id", "targetid", "redshift", "flux", "wavelength", "ivar"], dataset_list=["DESI-DR1"])
for r in res.records:
    row = want[r["sparcl_id"]]; name = f"b{int(row['TARGETID'])}"
    pickle.dump(dict(id=r["sparcl_id"], targetid=int(row["TARGETID"]), z=float(row["Z_SYS"]), z_pipeline=float(r["redshift"]), wave=np.asarray(r["wavelength"]),
                     flux=np.asarray(r["flux"]), ivar=np.asarray(r["ivar"]), R_FEII=float(row["R_FEII"]), FWHM_HB=float(row["FWHM_HB"]), SNR=float(row["SNR_ALL_MEDIAN"])),
                open(f"{D}/data/{name}.pkl", "wb"))
print("saved", len(res.records), "spectra")
