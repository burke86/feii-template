"""Download slice-sample DESI DR1 spectra from SPARCL (matching survey, as fetch_bridge.py does), one pickle per object.

Same keys as fetch_bridge.py plus R_FEII_UV and FWHM_MGII (NaN when Mg II is not measured). R_FEII and FWHM_HB are NaN when
H-beta is not covered. Existing pickles are skipped, never overwritten. Each saved pickle is checked: finite flux where
ivar > 0, and the rest-frame coverage includes the slice's key lines.
Usage: python fetch_slices.py sliceB_sample.fits B     (or sliceC_sample.fits C, sliceA_sample.fits A, sliceD_sample.fits D)
       import: from fetch_slices import fetch; fetch(table_rows)   (used by select_slices.py for the slice D BAL screen)
"""
import os, sys, pickle, numpy as np
from astropy.table import Table
from sparcl.client import SparclClient
D = "/Users/colinburke/research/feii_template"
LINES_BY_SLICE = {"A": (4861.0, 6563.0), "B": (4861.0, 6563.0), "C": (2800.0,), "D": (1549.0, 2800.0)}  # rest wavelengths that must be inside the good-pixel coverage
path = lambda tid: f"{D}/data/b{int(tid)}.pkl"

def fetch(s, client=None):
    """Download and pickle every row of table s whose pickle does not exist yet. Returns the number saved."""
    todo = s[[not os.path.exists(path(x)) for x in s["TARGETID"]]]
    if not len(todo): return 0
    c = client or SparclClient(); tids = [int(x) for x in todo["TARGETID"]]
    found = c.find(outfields=["sparcl_id", "targetid", "survey", "redshift"], constraints={"data_release": ["DESI-DR1"], "targetid": tids}, limit=1000)
    recs = found.records; print(len(recs), "SPARCL records for", len(tids), "targets")
    want = {}
    for row in todo:
        m = [r for r in recs if int(r["targetid"]) == int(row["TARGETID"]) and r.get("survey") == row["SURVEY"]]
        if not m: m = [r for r in recs if int(r["targetid"]) == int(row["TARGETID"])]
        if m: want[m[0]["sparcl_id"]] = row
        else: print("no SPARCL record for", int(row["TARGETID"]))
    if not want: return 0
    res = c.retrieve(uuid_list=list(want), include=["sparcl_id", "targetid", "redshift", "flux", "wavelength", "ivar"], dataset_list=["DESI-DR1"])
    f = lambda v: float(v) if np.isfinite(v) else np.nan
    n = 0
    for r in res.records:
        row = want[r["sparcl_id"]]; p = path(row["TARGETID"])
        if os.path.exists(p): continue
        pickle.dump(dict(id=r["sparcl_id"], targetid=int(row["TARGETID"]), z=float(row["Z_SYS"]), z_pipeline=float(r["redshift"]), wave=np.asarray(r["wavelength"]),
                         flux=np.asarray(r["flux"]), ivar=np.asarray(r["ivar"]), R_FEII=f(row["R_FEII"]), FWHM_HB=f(row["FWHM_HB"]), SNR=float(row["SNR_ALL_MEDIAN"]),
                         R_FEII_UV=f(row["R_FEII_UV"]), FWHM_MGII=f(row["FWHM_MGII"])), open(p, "wb"))
        n += 1
    print("saved", n, "spectra")
    return n

if __name__ == "__main__":
    s = Table.read(f"{D}/data/{sys.argv[1]}"); key = sys.argv[2]
    LINES = LINES_BY_SLICE[key]
    print(f"{len(s)} objects, {sum(os.path.exists(path(x)) for x in s['TARGETID'])} pickles already exist (skipped)")
    fetch(s)
    # verify every object in the table
    bad, lo, hi = [], [], []
    for row in s:
        p = path(row["TARGETID"])
        if not os.path.exists(p): bad.append((int(row["TARGETID"]), "missing")); continue
        d = pickle.load(open(p, "rb")); g = d["ivar"] > 0
        rest = d["wave"][g] / (1 + d["z"]); lo.append(rest.min()); hi.append(rest.max())
        why = []
        if not np.all(np.isfinite(d["flux"][g])): why.append("non-finite flux where ivar > 0")
        if g.mean() < 0.8: why.append(f"only {g.mean():.0%} pixels with ivar > 0")
        if d["targetid"] != int(row["TARGETID"]) or abs(d["z"] - row["Z_SYS"]) > 1e-6: why.append("targetid or z mismatch")
        if abs(d["z_pipeline"] - d["z"]) > 0.05: why.append(f"pipeline z {d['z_pipeline']:.3f} vs Z_SYS {d['z']:.3f}")
        for L in LINES:
            if not (rest.min() < L - 100 and rest.max() > L + 100): why.append(f"{L:.0f} A not covered")
        if why: bad.append((int(row["TARGETID"]), "; ".join(why)))
    print(f"slice {key}: rest coverage (ivar > 0) from {min(lo):.0f}-{max(lo):.0f} A (blue end) to {min(hi):.0f}-{max(hi):.0f} A (red end)")
    print(f"{len(s) - len(bad)} of {len(s)} pickles pass the checks")
    for b in bad: print("  FAIL", *b)
