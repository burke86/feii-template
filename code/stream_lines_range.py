"""Filter a Kurucz gf line file streamed on stdin into a compact npz line list.

Keeps WMIN < lambda_vac < WMAX A, E_low < ELOMAX eV, E_up < ELOMAX + 5.5 eV, log gf > GFMIN.
Lines whose upper (or lower) level is predicted (negative energy in Kurucz) are flagged.
Usage: curl ... | stream_lines_range.py out.npz species GFMIN ELOMAX WMIN WMAX
"""
import sys, numpy as np
out, species, GFMIN, ELOMAX = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
WMIN, WMAX = float(sys.argv[5]), float(sys.argv[6])
def air_to_vac(w):
    s2 = (1e4 / w) ** 2
    return w * (1 + 8.336624212083e-5 + 2.408926869968e-2 / (1.301065924522e2 - s2) + 1.599740894897e-4 / (3.892568793293e1 - s2))
W, G, EL, EU, ML, PR = [], [], [], [], [], []
n = 0
for line in sys.stdin:
    n += 1
    if len(line) < 80: continue
    try:
        wl = float(line[0:11]) * 10.0
    except ValueError:
        continue
    if wl > WMAX + 50: break
    if wl < WMIN - 10: continue
    gf = float(line[11:18])
    if gf <= GFMIN: continue
    e1, e2 = float(line[24:36]), float(line[52:64]); l1, l2 = line[41:52].strip(), line[69:80].strip()
    (elo, llo), (eup, lup) = sorted([(e1, l1), (e2, l2)], key=lambda t: abs(t[0]))
    elo_ev, eup_ev = abs(elo) / 8065.54, abs(eup) / 8065.54
    if elo_ev >= ELOMAX or eup_ev >= ELOMAX + 5.5: continue
    wv = air_to_vac(wl) if wl > 2000 else wl
    if not (WMIN < wv < WMAX): continue
    pred = (elo < 0) or (eup < 0)
    lo_t = llo.split()[-1] if llo else "?"
    # predicted upper levels have no reliable term label: group them by 0.25 eV upper-energy bins
    up_t = f"pred{eup_ev:.2f}"[:-1] if eup < 0 else (lup.split()[-1] if lup else "?")
    if eup < 0: up_t = "pred%.2f" % (np.floor(eup_ev / 0.25) * 0.25)
    W.append(wv); G.append(gf); EL.append(elo_ev); EU.append(eup_ev); ML.append(f"{species}:{lo_t}-{species}:{up_t}"); PR.append(pred)
np.savez(out, wave=np.array(W), loggf=np.array(G), elo=np.array(EL), eup=np.array(EU), mult=np.array(ML), predicted=np.array(PR))
print(f"{species}: read {n} lines, kept {len(W)} ({int(np.sum(PR))} with predicted levels), {len(set(ML))} multiplets")
