"""Build the data files shipped inside the package from the prototype's data directory.

The prototype keeps its line lists, fits and NMF bases in ``data/`` (git-ignored). This
script collects the pieces a collaborator needs into ``src/feii_template/data``:

- ``linelist.npz``: the Fe II, Ti II, Cr II and Fe III lines between 2000 and 6100 A
  (24,063 lines) with a boolean ``pruned`` flag for the 9,819 lines kept by the
  prototype's pruned list (``data/prune_keep.npz``).
- ``reference_fit.npz``: term strengths, free-parameter masks, widths and line-model
  values of the reference object's run-5 fit (09d2a2d9), used as the default warm start.
- ``nmf_basis_K{K}.npz``: line-space NMF bases (template mode), stored as float32.

Usage: python tools/make_package_data.py [prototype directory]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "research/feii_template")
OUT = Path(__file__).resolve().parents[1] / "src/feii_template/data"
OUT.mkdir(parents=True, exist_ok=True)

files = ["lines_FeII_hot", "lines_TiII", "lines_CrII", "lines_FeIII"]
parts = [np.load(SRC / "data" / f"{name}.npz") for name in files]
cat = {key: np.concatenate([p[key] for p in parts]) for key in ("wave", "loggf", "elo", "eup", "mult", "predicted")}
keep = (cat["wave"] > 2000.0) & (cat["wave"] < 6100.0)
cat = {k: v[keep] for k, v in cat.items()}
keys = np.array([f"{w:.3f}|{m}" for w, m in zip(cat["wave"], cat["mult"])])
prune = set(np.load(SRC / "data/prune_keep.npz")["keys"].tolist())
pruned = np.array([k in prune for k in keys])
mult_names, mult_index = np.unique(cat["mult"], return_inverse=True)
np.savez_compressed(
    OUT / "linelist.npz",
    wave=cat["wave"], loggf=cat["loggf"], elo=cat["elo"].astype(np.float32), eup=cat["eup"].astype(np.float32),
    mult_names=mult_names, mult_index=mult_index.astype(np.int32), predicted=cat["predicted"], pruned=pruned,
    source=np.array("Kurucz gf2601.lines (Fe II), gf2201.pos (Ti II), gf2401.pos (Cr II), gf2602.pos (Fe III); "
                    "log gf > -4, E_low < 9 eV, E_up < 14.5 eV, vacuum wavelengths 2000-6100 A"),
)
print(f"linelist: {len(keys)} lines, {pruned.sum()} in the pruned list")

L = pickle.load(open(SRC / "data/fitopt_line5_09d2a2d9.pkl", "rb"))
p = L["params"]
ref = dict(
    object_id=np.array("09d2a2d9"), z=np.array(L["z"]),
    mult_names=np.asarray(L["mnames"]), up_names=np.asarray(L["unames"]), lo_names=np.asarray(L["lnames"]),
    theta=np.asarray(p["theta"]), th_up=np.asarray(p["th_up"]), th_lo=np.asarray(p["th_lo"]),
    m_mult=np.asarray(L["masks"]["m_mult"]), m_up=np.asarray(L["masks"]["m_up"]), m_lo=np.asarray(L["masks"]["m_lo"]),
    species=np.array(["CrII", "FeII", "FeIII", "TiII"]), log_sp=np.asarray(p["log_sp"]),
)
for k in ("u_fw1", "v_fe", "log_fwhm_fe3", "v_fe3", "v_b", "log_fwhm_b", "log_fb", "log_ho", "mg_log_ftot", "mg_log_scale",
          "v_mg", "log_fn", "v_n", "log_fwhm_n"):
    ref[k] = np.asarray(p[k])
np.savez_compressed(OUT / "reference_fit.npz", **ref)
print("reference fit saved")

for K in (1, 2, 3, 4):
    path = SRC / "data" / f"nmf_basis_K{K}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True)
        np.savez_compressed(OUT / f"nmf_basis_K{K}.npz", line_keys=d["line_keys"], H=d["H"].astype(np.float32),
                            fwhm_render=d["fwhm_render"], objs=d["objs"])
print("NMF bases saved")
