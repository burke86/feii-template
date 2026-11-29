"""Expand the bridge sample: same cuts as select_bridge.py, plus a luminosity split (32 cells), up to 4 per cell,
excluding objects already selected. Writes data/bridge_sample2.fits (new objects only)."""
import numpy as np
from astropy.table import Table
D = "/Users/colinburke/research/feii_template"
t = Table.read(f"{D}/data/vac_bridge_z060_075.fits")
o = np.lexsort((-t["SNR_ALL_MEDIAN"], t["TARGETID"])); t = t[o]; _, first = np.unique(t["TARGETID"], return_index=True); t = t[first]
hb = np.asarray(t["HBETA_BR"])
m = (hb[:, 4] > 0) & (hb[:, 3] > 0) & (np.asarray(t["FE_OPT_EW"])[:, 0] >= 0) & (t["LOGL3000"] > 0) & (t["LOGL5100"] > 0) & (t["LOGL2500"] > 0)
m &= (t["SNR_ALL_MEDIAN"] >= 15) & (t["BAL_FLAG"] != 1) & (t["FRAC_HOST_5100"] < 0.2) & (t["EBV"] < 0.08)
t = t[m]
a_opt = -1 - (t["LOGL5100"] - t["LOGL3000"]) / np.log10(5100 / 3000); a_uv = -1 - (t["LOGL3000"] - t["LOGL2500"]) / np.log10(3000 / 2500)
h, e = np.histogram(a_opt, bins=np.arange(-2.0, 1.01, 0.05)); peak = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
d = a_uv - a_opt; dm = np.median(d); ds = 1.4826 * np.median(np.abs(d - dm))
t = t[(a_opt > peak - 0.3) & (np.abs(d - dm) < 2.5 * ds)]
old = set(int(x) for x in Table.read(f"{D}/data/bridge_sample.fits")["TARGETID"])
t = t[[int(x) not in old for x in t["TARGETID"]]]
rfe = np.asarray(t["FE_OPT_EW"])[:, 0] / np.asarray(t["HBETA_BR"])[:, 4]; fw = np.asarray(t["HBETA_BR"])[:, 3]; L = np.asarray(t["LOGL5100"])
t["R_FEII"] = rfe; t["FWHM_HB"] = fw
Lmid = np.median(L); print(f"{len(t)} candidates after cuts (excluding the first sample); luminosity split at log L5100 = {Lmid:.2f}")
RB, FB = [0, 0.5, 1.0, 1.5, 2.5], [1000, 2000, 3500, 5000, 8000]
pick = []
for lo_L, hi_L, lab in ((0, Lmid, "low L"), (Lmid, 99, "high L")):
    print(f"  {lab}:")
    for i in range(4):
        row = []
        for j in range(4):
            mm = np.where((rfe >= RB[i]) & (rfe < RB[i + 1]) & (fw >= FB[j]) & (fw < FB[j + 1]) & (L >= lo_L) & (L < hi_L))[0]
            best = mm[np.argsort(-np.asarray(t["SNR_ALL_MEDIAN"])[mm])][:4]; pick += list(best); row.append(f"{len(mm):4d}/{len(best)}")
        print(f"    R {RB[i]:.1f}-{RB[i+1]:.1f}: " + "  ".join(row))
s = t[np.array(pick, dtype=int)]; s.write(f"{D}/data/bridge_sample2.fits", overwrite=True)
print(f"selected {len(s)} new objects; S/N {np.min(s['SNR_ALL_MEDIAN']):.0f}-{np.max(s['SNR_ALL_MEDIAN']):.0f}")
