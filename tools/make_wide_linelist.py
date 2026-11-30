"""Build the wide (1150-9300 A) line list shipped as data/linelist_wide.npz.

Inputs are the prototype's Kurucz extracts over 1150-9300 A (data/lines_<species>_wide.npz,
written by code/stream_lines_range.py with log gf > -4, E_low < 9 eV, E_up < 14.5 eV).
Inside 2000-6100 A the ``pruned`` flag is the prototype's pruned list (lines carrying
99.9% of each species' flux in seven early fits). Outside that range no fits exist yet,
so a line is kept when its Boltzmann strength proxy log gf - 0.504 E_up (T = 1e4 K) is
above the 5th percentile of that proxy among the kept lines of its species inside
2000-6100 A.

Usage: python tools/make_wide_linelist.py [prototype directory]
"""
import sys
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "research/feii_template")
OUT = Path(__file__).resolve().parents[1] / "src/feii_template/data/linelist_wide.npz"
files = ["lines_FeII_hot_wide", "lines_TiII_wide", "lines_CrII_wide", "lines_FeIII_wide", "lines_NiII_wide"]
parts = [np.load(SRC / "data" / f"{name}.npz") for name in files]
cat = {key: np.concatenate([p[key] for p in parts]) for key in ("wave", "loggf", "elo", "eup", "mult", "predicted")}
keys = np.array([f"{w:.3f}|{m}" for w, m in zip(cat["wave"], cat["mult"])])
prune = set(np.load(SRC / "data/prune_keep.npz")["keys"].tolist())
inside = (cat["wave"] > 2000.0) & (cat["wave"] < 6100.0)
species = np.array([m.split(":")[0] for m in cat["mult"]])
proxy = cat["loggf"] - 0.504 * cat["eup"]
pruned = np.array([k in prune for k in keys]) & inside
fe_thr = np.percentile(proxy[(species == "FeII") & pruned], 5)
for s in np.unique(species):
    ref = proxy[(species == s) & pruned]
    # Species without a pruned reference (Ni II, added later) use the Fe II threshold.
    thr = np.percentile(ref, 5) if len(ref) else fe_thr
    if len(ref) == 0:
        keep_all = species == s
        pruned |= keep_all & (proxy > thr)
        print(f"{s}: no pruned reference; kept {int((keep_all & pruned).sum())} of {int(keep_all.sum())} with the Fe II threshold {thr:.2f}")
        continue
    out = (species == s) & ~inside
    pruned |= out & (proxy > thr)
    print(f"{s}: kept inside {int(((species == s) & pruned & inside).sum())}, outside {int((out & pruned).sum())} "
          f"of {int(out.sum())} (proxy threshold {thr:.2f})")
mult_names, mult_index = np.unique(cat["mult"], return_inverse=True)
np.savez_compressed(
    OUT, wave=cat["wave"], loggf=cat["loggf"], elo=cat["elo"].astype(np.float32), eup=cat["eup"].astype(np.float32),
    mult_names=mult_names, mult_index=mult_index.astype(np.int32), predicted=cat["predicted"], pruned=pruned,
    source=np.array("Kurucz gf2601.lines (Fe II), gf2201.pos (Ti II), gf2401.pos (Cr II), gf2602.pos (Fe III), gf2801.pos (Ni II); "
                    "log gf > -4, E_low < 9 eV, E_up < 14.5 eV, vacuum 1150-9300 A; pruned = prototype list inside "
                    "2000-6100 A, Boltzmann-proxy cut outside"),
)
print(f"wrote {OUT}: {len(keys)} lines, {pruned.sum()} kept")
