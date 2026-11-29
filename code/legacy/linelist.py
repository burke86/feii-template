"""Parse Kurucz gf2601.pos (Fe II) into a vacuum-wavelength line list with multiplet (lower term - upper term) labels."""
import sys, numpy as np
def air_to_vac(w):  # Morton (2000), A
    s2 = (1e4 / w) ** 2
    return w * (1 + 8.336624212083e-5 + 2.408926869968e-2 / (1.301065924522e2 - s2) + 1.599740894897e-4 / (3.892568793293e1 - s2))
rows = []
for line in open(sys.argv[1]):
    if len(line) < 80: continue
    wl = float(line[0:11]) * 10.0  # nm -> A; Kurucz wavelengths are in air above 200 nm
    loggf = float(line[11:18]); e1 = float(line[24:36]); l1 = line[41:52].strip(); e2 = float(line[52:64]); l2 = line[69:80].strip()
    if wl > 2000: wl = air_to_vac(wl)
    elo, eup, llo, lup = (e1, e2, l1, l2) if abs(e1) < abs(e2) else (e2, e1, l2, l1)
    rows.append((wl, loggf, abs(elo) / 8065.54, abs(eup) / 8065.54, llo.split()[-1] + "-" + lup.split()[-1]))
w, gf, elo, eup = (np.array([r[i] for r in rows]) for i in range(4)); mult = np.array([r[4] for r in rows])
GFMIN = float(sys.argv[3]) if len(sys.argv) > 3 else -3.0
ELOMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 4.5
sel = (w > 2000) & (w < 6100) & (elo < ELOMAX) & (gf > GFMIN) & (eup < ELOMAX + 5.5)
np.savez(sys.argv[2], wave=w[sel], loggf=gf[sel], elo=elo[sel], eup=eup[sel], mult=mult[sel])
print(f"{sel.sum()} lines, {len(set(mult[sel]))} multiplets")
