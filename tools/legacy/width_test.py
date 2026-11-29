"""Metal-width test: fit objects with and without the H-beta width tie and compare with run 5.

Usage: python tools/width_test.py --tie 0.75 --label tie075 [--out validation/width_test] [objects...]
       python tools/width_test.py --label notie [objects...]

Fits all objects with ``fit_spectra`` (reference warm start, package defaults) and
writes, per object, the fit, a comparison PDF against the prototype's run-5 fit and
one row of a summary table (``summary_<label>.csv``): metal and broad H-beta FWHMs,
chi2/N, broad H-gamma/H-beta and H-delta/H-beta flux ratios, and the metal flux
within +-5000 km/s of H-gamma and H-delta.
"""
import argparse
import csv
import dataclasses
import json
import pickle
import time
from pathlib import Path

import numpy as np

from feii_template.config import C_KMS, FitSettings
from feii_template.fitting import fit_spectra
from feii_template.lines import make_broad_line_component
from feii_template.plotting import compare_figure
from feii_template.spectra import load_spectrum

PROTO = Path.home() / "research/feii_template/data"
DEFAULT = [
    "09d2a2d9", "b39627323707753418", "b39627515433587585", "b39627631330591984",
    "b39627502364135718", "b39628291241411516", "b39633461291518618", "b39632961250788832",
]
WINDOWS = {"Hg": 4341.68, "Hd": 4102.89}


def window_flux(wave, flux, center, kms=5000.0):
    k = np.abs(wave - center) < center * kms / C_KMS
    return float(np.trapezoid(flux[k], wave[k])) if k.sum() > 1 else float("nan")


def broad_ratios(line_params, names):
    """Broad H-gamma/H-beta and H-delta/H-beta flux ratios from the broad-line component."""
    f_hb = np.exp(np.asarray(line_params["log_f_hb"], float)).sum()
    hg = float(np.exp(float(np.ravel(line_params["log_hg_hb"])[0])))
    other = [n for n in names if n not in ("Hb", "Hg")]
    f_hd = float(np.exp(np.asarray(line_params["log_f_other"], float))[other.index("Hd")].sum()) if "Hd" in other else np.nan
    return hg, f_hd / f_hb


ap = argparse.ArgumentParser()
ap.add_argument("objects", nargs="*", default=DEFAULT)
ap.add_argument("--tie", type=float, default=None, help="width_tie_ratio (omit for no tie)")
ap.add_argument("--label", required=True)
ap.add_argument("--out", default="validation/width_test")
args = ap.parse_args()
out = Path(args.out)
(out / "figures").mkdir(parents=True, exist_ok=True)
base = FitSettings()
settings = dataclasses.replace(base, feii=dataclasses.replace(base.feii, width_tie_ratio=args.tie))
specs = [load_spectrum(PROTO / f"{o}.pkl", settings) for o in args.objects]
t0 = time.time()
results = fit_spectra(specs, settings, feii_inits=["reference"] * len(specs))
rows = []
for o, r in zip(args.objects, results):
    r.save(out / f"fit_{args.label}_{o}.pkl")
    row = compare_figure(r, PROTO / f"fitopt_line5_{o}.pkl", out / "figures" / f"compare_{args.label}_{o}.pdf")
    proto = pickle.load(open(PROTO / f"fitopt_line5_{o}.pkl", "rb"))
    u = float(proto["params"]["u_fw1"])
    names = list(make_broad_line_component(settings.lines).metadata["line_names"])
    hg_hb, hd_hb = broad_ratios(r.line_params, names)
    w = r.logs["width"]
    row.update(
        label=args.label, tie_ratio=args.tie,
        metal_fwhm=w["metal_fwhm_kms"], hbeta_fwhm=w["hbeta_fwhm_kms"],
        metal_fwhm_run5=300.0 + 4700.0 / (1.0 + np.exp(-u)),
        hg_hb=hg_hb, hd_hb=hd_hb,
        metal_in_hg=window_flux(r.wave_rest, r.parts["fe"] * (1 + r.z), WINDOWS["Hg"]),
        metal_in_hd=window_flux(r.wave_rest, r.parts["fe"] * (1 + r.z), WINDOWS["Hd"]),
        seconds_total=time.time() - t0,
    )
    rows.append(row)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
with open(out / f"summary_{args.label}.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
print(f"done in {time.time() - t0:.0f} s")
