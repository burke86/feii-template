"""Masked NMF basis from the training fits of all slices, then the spectral export for jaxsedfit.

Usage: python tools/build_basis_run.py <learn label> [--k 1 2 3 4 5 6] [--export 2 3 4 6]

Reads training/split.json and training/<label>_<slice>/fit_<object>.pkl for the
training objects only (held-out objects never enter the basis). Writes
training/basis/nmf_basis_K{K}.npz (line space, for template mode) and
training/basis/feii_desi_nmf_K{K}.npz (spectral, for jaxsedfit).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from feii_template import nmf

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
ap.add_argument("--export", type=int, nargs="+", default=[2, 3, 4, 6])
args = ap.parse_args()
root = Path("training")
split = json.load(open(root / "split.json"))
CHI2_MAX = 3.5  # skip failed fits (e.g. unflagged BAL troughs in slice C) so they do not shape the basis
chi2 = {}
for summary in root.glob(f"{args.label}_*/summary.jsonl"):
    for line in open(summary):
        r = json.loads(line)
        chi2[r["object"]] = r["chi2_n"]
files, skipped = [], []
for sl, key in (("bridge", "bridge_train"), ("sliceA", "sliceA_train"), ("sliceB", "sliceB_train"),
                ("sliceC", "sliceC_train"), ("sliceD", "sliceD_train"), ("bridge", "bridge_new")):
    for o in split.get(key, []):
        f = root / f"{args.label}_{sl}" / f"fit_{o}.pkl"
        if f.exists():
            (skipped if chi2.get(o, 0.0) > CHI2_MAX else files).append(str(f) if chi2.get(o, 0.0) <= CHI2_MAX else f"{o} ({chi2[o]:.2f})")
print(f"{len(files)} training fits; skipped (chi2/N > {CHI2_MAX}): {', '.join(skipped) or 'none'}", flush=True)
out = root / "basis"
nmf.run_masked(files, out, k_values=tuple(args.k))
for K in args.export:
    subprocess.run([sys.executable, "tools/export_basis.py", str(out / f"nmf_basis_K{K}.npz"),
                    str(out / f"feii_desi_nmf_K{K}.npz")], check=True)
