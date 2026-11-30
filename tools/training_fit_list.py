"""Print the training-fit pickles that enter the basis (all slices, chi2/N <= 3.5), space separated."""
import glob
import json
from pathlib import Path

CHI2_MAX = 3.5
split = json.load(open("training/split.json"))
chi2 = {}
for summary in glob.glob("training/learn_*/summary.jsonl"):
    for line in open(summary):
        r = json.loads(line)
        chi2[r["object"]] = r["chi2_n"]
files = []
for sl, key in (("bridge", "bridge_train"), ("sliceA", "sliceA_train"), ("sliceB", "sliceB_train"),
                ("sliceC", "sliceC_train"), ("sliceD", "sliceD_train"), ("bridge", "bridge_new")):
    for o in split.get(key, []):
        f = Path(f"training/learn_{sl}/fit_{o}.pkl")
        if f.exists() and chi2.get(o, 0.0) <= CHI2_MAX:
            files.append(str(f))
print(" ".join(files))
