"""Training fits in chunks: resumable, one compiled program per chunk and pass.

Usage: python tools/train_batch.py --set bridge_train [--set bridge_new] --label bridge_tie075 --tie 0.75
       [--chunk 8] [--out training]

Objects come from training/split.json. A fit whose output file exists is skipped, so
the script can be restarted. Each chunk runs in a try block, so one failure does not
stop the night. Writes training/<label>/fit_<object>.pkl and appends one JSON line per
object to training/<label>/summary.jsonl.
"""
import argparse
import dataclasses
import json
import time
import traceback
from pathlib import Path

import jax
import numpy as np

from feii_template.config import C_KMS, FitSettings
from feii_template.fitting import fit_spectra
from feii_template.lines import make_broad_line_component
from feii_template.spectra import load_spectrum

PROTO = Path.home() / "research/feii_template/data"


def window_flux(wave, flux, center, kms=5000.0):
    k = np.abs(wave - center) < center * kms / C_KMS
    return float(np.trapezoid(flux[k], wave[k])) if k.sum() > 1 else float("nan")


def summary_row(o, r, names):
    lp = r.line_params
    f_hb = float(np.exp(np.asarray(lp["log_f_hb"], float)).sum())
    other = [n for n in names if n not in ("Hb", "Hg")]
    f_hd = float(np.exp(np.asarray(lp["log_f_other"], float))[other.index("Hd")].sum()) if "Hd" in other else np.nan
    fe = r.parts["fe"] * (1 + r.z)
    return dict(
        object=o, z=r.z, chi2_n=r.chi2 / r.n, n=r.n,
        metal_fwhm=r.logs["width"]["metal_fwhm_kms"], hbeta_fwhm=r.logs["width"]["hbeta_fwhm_kms"],
        hg_hb=float(np.exp(float(np.ravel(lp["log_hg_hb"])[0]))), hd_hb=f_hd / f_hb,
        metal_in_hg=window_flux(r.wave_rest, fe, 4341.68), metal_in_hd=window_flux(r.wave_rest, fe, 4102.89),
        pass1_chi2_n=(r.pass1["chi2"] / r.pass1["n"]) if r.pass1 else float("nan"),
    )


ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", required=True, help="key in training/split.json (repeatable)")
ap.add_argument("--label", required=True)
ap.add_argument("--tie", type=float, default=None)
ap.add_argument("--chunk", type=int, default=8)
ap.add_argument("--out", default="training")
ap.add_argument("--rest-range", type=float, nargs=2, default=None, help="fitted rest range (A); default package")
ap.add_argument("--line-list", default=None, help="line list name or npz path; default package (pruned)")
ap.add_argument("--extra-windows", type=float, nargs="*", default=(),
                help="rest wavelengths (A) of strong lines added to the window rule")
ap.add_argument("--mode", default="learn", choices=["learn", "template"])
ap.add_argument("--basis", default=None, help="line-space basis npz for template mode")
args = ap.parse_args()
split = json.load(open(Path(args.out) / "split.json"))
objects = [o for key in args.set for o in split[key]]
out = Path(args.out) / args.label
out.mkdir(parents=True, exist_ok=True)
base = FitSettings()
feii_cfg = dataclasses.replace(base.feii, width_tie_ratio=args.tie)
if args.rest_range is not None:
    lo, hi = args.rest_range
    feii_cfg = dataclasses.replace(feii_cfg, fit_range=(lo + 50.0, hi - 50.0), grid_min=lo - 150.0, grid_max=hi + 250.0)
if args.line_list is not None:
    feii_cfg = dataclasses.replace(feii_cfg, line_list=args.line_list)
if args.extra_windows:
    feii_cfg = dataclasses.replace(feii_cfg, window_lines=tuple(feii_cfg.window_lines) + tuple(args.extra_windows))
settings = dataclasses.replace(base, feii=feii_cfg, mode=args.mode,
                               **({"rest_range": tuple(args.rest_range)} if args.rest_range is not None else {}))
print("settings:", {"rest_range": settings.rest_range, "fit_range": feii_cfg.fit_range,
                    "grid": (feii_cfg.grid_min, feii_cfg.grid_max), "line_list": feii_cfg.line_list,
                    "windows": feii_cfg.window_lines, "tie": feii_cfg.width_tie_ratio}, flush=True)
names = list(make_broad_line_component(settings.lines).metadata["line_names"])
todo = [o for o in objects if not (out / f"fit_{o}.pkl").exists()]
print(f"{time.strftime('%I:%M %p')} {len(objects)} objects, {len(todo)} to fit, label {args.label}, tie {args.tie}", flush=True)
for start in range(0, len(todo), args.chunk):
    chunk = todo[start:start + args.chunk]
    t0 = time.time()
    try:
        specs = [load_spectrum(PROTO / f"{o}.pkl", settings) for o in chunk]
        results = fit_spectra(specs, settings, feii_inits=["reference"] * len(specs), verbose=False,
                              basis=args.basis)
        with open(out / "summary.jsonl", "a") as fh:
            for o, r in zip(chunk, results):
                r.save(out / f"fit_{o}.pkl")
                fh.write(json.dumps(summary_row(o, r, names)) + "\n")
        print(f"{time.strftime('%I:%M %p')} chunk {start // args.chunk + 1}: {len(chunk)} fits in {time.time() - t0:.0f} s; "
              f"chi2/N {', '.join(f'{r.chi2 / r.n:.2f}' for r in results)}", flush=True)
    except Exception:  # keep going with the next chunk
        print(f"{time.strftime('%I:%M %p')} chunk {start // args.chunk + 1} FAILED ({', '.join(chunk)}):", flush=True)
        traceback.print_exc()
    jax.clear_caches()
print(f"{time.strftime('%I:%M %p')} done", flush=True)
