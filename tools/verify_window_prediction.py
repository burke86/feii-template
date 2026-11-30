"""Check that metal emission under strong lines is predicted, not fitted: learning fits with and without
FeIIModelConfig.predict_in_windows on one object, then the metal flux inside each strong-line window
relative to the windows' neighbors, and a figure of both metal spectra.

Usage: python tools/verify_window_prediction.py <object> <slice> [--out validation/window_prediction]
"""
import argparse
import dataclasses
import json
import pickle
from pathlib import Path

import numpy as np

from feii_template.config import C_KMS
from feii_template.fitting import fit_spectra
from feii_template.spectra import load_spectrum
from feii_template.training import SLICES, STRONG_LINES_REST, slice_settings, spectra_dir

ap = argparse.ArgumentParser()
ap.add_argument("object")
ap.add_argument("slice", choices=list(SLICES))
ap.add_argument("--out", default="validation/window_prediction")
ap.add_argument("--spectra", default=None)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def window_ratio(w, fe, lam, inner=3000.0, outer=(5000.0, 9000.0)):
    """Mean metal flux within +-inner km/s of lam over the mean in the side bands outer[0]-outer[1] km/s."""
    v = (w / lam - 1.0) * C_KMS
    core = np.abs(v) < inner
    side = (np.abs(v) > outer[0]) & (np.abs(v) < outer[1])
    if core.sum() < 5 or side.sum() < 5:
        return np.nan
    return float(np.mean(fe[core]) / max(np.mean(fe[side]), 1e-30))


rows = {}
VARIANTS = (("fitted_in_windows", False, False), ("predicted_in_windows", True, False),
            ("predicted_species_mean", True, True), ("predicted_v2", True, False), ("predicted_v3", True, False), ("predicted_v4", True, False), ("predicted_v5", True, False))
# predicted_v2: strong-line windows only, slice D from 1230 A, Ni II in the line list, and jaxsedfit's
# line table with broad Al II 1671 and broad He II untied from broad O III] (run with that jaxsedfit).
# predicted_v3: as v2, but every window line (all species, all windows, Mg II too) keeps its own terms and
# Fe II multiplet deviation; only the stop-gradient acts in the windows. (Run with window_own_term_min_frac=0.)
# predicted_v4: as v3, but terms with < 50% of their line strength outside the windows take the species mean
# (window_terms="hybrid"), +-10,000 km/s windows for the broad UV lines, and term_bound=3.
# predicted_v5: the package defaults of round 2 (window_terms="species_mean" in every window, Mg II included).
# A label's fit is only computed when its pickle is missing; each label records the code of the run that made it.
for label, predict, fe_all in VARIANTS:
    path = out / f"fit_{args.object}_{label}.pkl"
    if not path.exists():
        s = slice_settings(args.slice)
        s = dataclasses.replace(s, feii=dataclasses.replace(s.feii, predict_in_windows=predict, fe_window_all=fe_all))
        spec = load_spectrum(spectra_dir(args.spectra) / f"{args.object}.pkl", s)
        r = fit_spectra([spec], s, feii_inits=["reference"], verbose=False)[0]
        r.save(path)
    d = pickle.load(open(path, "rb"))
    w, fe, y = d["wave_rest"], d["parts"]["fe"], d["flux"]
    ratios = {name: window_ratio(w, fe, lam) for name, lam in STRONG_LINES_REST.items()}
    rows[label] = dict(chi2_n=d["chi2"] / d["n"], ratios={k: v for k, v in ratios.items() if np.isfinite(v)},
                       metal_share_1400_3000=float(np.mean(fe[(w > 1400) & (w < 3000)]) / np.mean(y[(w > 1400) & (w < 3000)])))
    print(label, json.dumps({k: (round(v, 3) if isinstance(v, float) else {kk: round(vv, 2) for kk, vv in v.items()})
                             for k, v in rows[label].items()}), flush=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from feii_template.plotting import use_style

use_style()
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.2]))
for label, color in (("predicted_v4", "#2b6cb0"), ("predicted_v5", "#c53030")):
    d = pickle.load(open(out / f"fit_{args.object}_{label}.pkl", "rb"))
    w = d["wave_rest"]
    ax[0].plot(w, d["parts"]["fe"], color=color, lw=1.0,
               label=f"metals, {label.replace('_', ' ')} ($\\chi^2/N$ = {d['chi2'] / d['n']:.2f})")
    ax[1].plot(w, np.convolve((d["flux"] - d["parts"]["total"]) / d["err"], np.ones(25) / 25, mode="same"), color=color, lw=0.8)
# The composite template's Fe II from the first (composite-template) pass of the same object.
d1 = pickle.load(open(out / f"fit_{args.object}_fitted_in_windows.pkl", "rb"))
p1 = d1.get("pass1") or {}
if "parts" in p1 and "feii_builtin" in p1["parts"]:
    ax[0].plot(d1["wave_rest"], p1["parts"]["feii_builtin"], color="0.35", lw=1.0, ls="--",
               label=f"Fe II, composite template (pass 1, $\\chi^2/N$ = {p1['chi2'] / p1['n']:.2f})")
    ax[0].legend(fontsize=8)
for a in ax:
    for name, lam in STRONG_LINES_REST.items():
        if w.min() < lam < w.max():
            a.axvspan(lam * (1 - 3000 / C_KMS), lam * (1 + 3000 / C_KMS), color="0.85", zorder=0)
ax[0].set_ylabel(r"metal $f_\lambda$ (rest frame)")
ax[0].legend(fontsize=8)
ax[0].set_title(f"{args.object} ({args.slice}): grey bands are +-3000 km/s around strong lines", fontsize=10)
ax[1].axhline(0, color="0.5", lw=0.6)
ax[1].set_ylim(-4, 4)
ax[1].set_ylabel("(data - model) / sigma\n(25-px mean)")
ax[1].set_xlabel("Rest-frame wavelength (Å)")
fig.tight_layout()
fig.savefig(out / f"window_prediction_{args.object}.pdf")
print("figure:", out / f"window_prediction_{args.object}.pdf")
