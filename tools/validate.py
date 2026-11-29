"""Fit validation objects with the package and compare with the prototype's run-5 fits.

Usage: python tools/validate.py [--init reference|prototype] [--out validation] [objects...]

Fits all objects with ``fit_spectra`` (one compiled program per pass), saves each
result, a comparison PDF per object and a summary table (``summary_<init>.csv``).
"""
import argparse
import csv
import json
import time
from pathlib import Path

from feii_template.config import FitSettings
from feii_template.fitting import fit_spectra
from feii_template.plotting import compare_figure, plot_components
from feii_template.spectra import load_spectrum

PROTO = Path.home() / "research/feii_template/data"
DEFAULT = ["09d2a2d9", "b39627515433587585", "b39627631330591984", "b39627323707753418"]

ap = argparse.ArgumentParser()
ap.add_argument("objects", nargs="*", default=DEFAULT)
ap.add_argument("--init", default="reference", choices=["reference", "prototype"])
ap.add_argument("--out", default="validation")
ap.add_argument("--proto-dir", default=str(PROTO))
args = ap.parse_args()
out = Path(args.out)
(out / "figures").mkdir(parents=True, exist_ok=True)
proto = Path(args.proto_dir)
settings = FitSettings()
specs = [load_spectrum(proto / f"{o}.pkl", settings) for o in args.objects]
inits = ["reference"] * len(specs) if args.init == "reference" else [proto / f"fitopt_line5_{o}.pkl" for o in args.objects]
t0 = time.time()
results = fit_spectra(specs, settings, feii_inits=inits)
rows = []
for o, r in zip(args.objects, results):
    r.save(out / f"fit_{args.init}_{o}.pkl")
    row = compare_figure(r, proto / f"fitopt_line5_{o}.pkl", out / "figures" / f"compare_{args.init}_{o}.pdf")
    plot_components(r, out / "figures" / f"components_{args.init}_{o}.pdf")
    row["seconds_total"] = time.time() - t0
    rows.append(row)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
with open(out / f"summary_{args.init}.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
print(f"done in {time.time() - t0:.0f} s")
