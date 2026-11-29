"""Command-line entry points (installed as ``feii-*`` console scripts).

Each command also runs as ``python -m feii_template.cli <command> ...``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _settings(path: str | None):
    from .config import FitSettings, load_config

    return load_config(path) if path else FitSettings()


def build_linelist_main(argv=None):
    from .linelist import build_linelist

    ap = argparse.ArgumentParser(description="Build the metal line list from the Kurucz files.")
    ap.add_argument("out", help="output .npz")
    ap.add_argument("--fe2", help="local Fe II file (default: download gf2601.lines)")
    ap.add_argument("--ti2", help="local Ti II file (default: download gf2201.pos)")
    ap.add_argument("--cr2", help="local Cr II file (default: download gf2401.pos)")
    ap.add_argument("--fe3", help="local Fe III file (default: download gf2602.pos)")
    ap.add_argument("--prune-keys", help="npz with 'keys' of the lines to flag as pruned")
    ap.add_argument("--gf-min", type=float, default=-4.0)
    ap.add_argument("--elo-max", type=float, default=9.0)
    a = ap.parse_args(argv)
    from .linelist import KURUCZ_URLS

    src = dict(KURUCZ_URLS)
    for key, val in (("FeII", a.fe2), ("TiII", a.ti2), ("CrII", a.cr2), ("FeIII", a.fe3)):
        if val:
            src[key] = val
    build_linelist(a.out, src, a.prune_keys, gf_min=a.gf_min, elo_max=a.elo_max)


def stream_vac_main(argv=None):
    from .catalog import VAC_URL, stream_vac

    ap = argparse.ArgumentParser(description="Stream the Wu & Shen (2026) DESI DR1 quasar VAC and keep one redshift slice.")
    ap.add_argument("out", help="output FITS table")
    ap.add_argument("--zmin", type=float, default=0.6)
    ap.add_argument("--zmax", type=float, default=0.75)
    ap.add_argument("--url", default=VAC_URL)
    a = ap.parse_args(argv)
    stream_vac(a.out, a.zmin, a.zmax, a.url)


def select_main(argv=None):
    from .catalog import select_sample

    ap = argparse.ArgumentParser(description="Select quasars across the EV1 plane from a VAC slice.")
    ap.add_argument("vac", help="FITS table from feii-stream-vac")
    ap.add_argument("out", help="output sample FITS table")
    ap.add_argument("--per-cell", type=int, default=3)
    ap.add_argument("--exclude", help="earlier sample to skip (expansion)")
    ap.add_argument("--luminosity-split", action="store_true", help="repeat the grid below and above the median L5100")
    ap.add_argument("--log", help="write the selection log here")
    a = ap.parse_args(argv)
    select_sample(a.vac, a.out, a.per_cell, a.exclude, a.luminosity_split, a.log)


def fetch_main(argv=None):
    from .catalog import fetch_spectra

    ap = argparse.ArgumentParser(description="Download a sample's DESI DR1 spectra from SPARCL.")
    ap.add_argument("sample", help="FITS table from feii-select")
    ap.add_argument("outdir", help="directory for one pickle per object")
    a = ap.parse_args(argv)
    fetch_spectra(a.sample, a.outdir)


def fit_main(argv=None):
    from .fitting import fit_spectrum
    from .plotting import plot_components
    from .spectra import load_spectrum

    ap = argparse.ArgumentParser(description="Fit one spectrum with jaxsedfit and the metal line model.")
    ap.add_argument("spectrum", help="spectrum pickle (wave, flux, ivar, z)")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--config", help="YAML or JSON FitSettings")
    ap.add_argument("--mode", choices=["learn", "template"], help="override the config's mode")
    ap.add_argument("--basis", help="template basis: K (shipped) or an .npz path")
    ap.add_argument("--init", default="reference", help="'reference' or a prototype fit pickle")
    ap.add_argument("--ssp", help="DSPS SSP file (default: tempdata.h5)")
    a = ap.parse_args(argv)
    s = _settings(a.config)
    if a.ssp:
        s.ssp_file = a.ssp
    if a.mode:
        s.mode = a.mode
    basis = int(a.basis) if a.basis and a.basis.isdigit() else a.basis
    spec = load_spectrum(a.spectrum, s)
    r = fit_spectrum(spec, s, feii_init=a.init, basis=basis)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r.save(out / f"fit_{spec.object_id}.pkl")
    plot_components(r, out / f"components_{spec.object_id}.pdf")
    print(f"{spec.object_id}: chi2/N {r.chi2_n:.3f}; saved to {out}")


def fit_batch_main(argv=None):
    from .fitting import fit_spectra
    from .spectra import load_spectrum

    ap = argparse.ArgumentParser(description="Fit several spectra with one compiled program per pass.")
    ap.add_argument("spectra", nargs="+", help="spectrum pickles")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--config", help="YAML or JSON FitSettings")
    ap.add_argument("--mode", choices=["learn", "template"])
    ap.add_argument("--basis", help="template basis: K (shipped) or an .npz path")
    ap.add_argument("--ssp", help="DSPS SSP file (default: tempdata.h5)")
    a = ap.parse_args(argv)
    s = _settings(a.config)
    if a.ssp:
        s.ssp_file = a.ssp
    if a.mode:
        s.mode = a.mode
    basis = int(a.basis) if a.basis and a.basis.isdigit() else a.basis
    specs = [load_spectrum(p, s) for p in a.spectra]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in fit_spectra(specs, s, basis=basis):
        r.save(out / f"fit_{r.object_id}.pkl")
        print(f"{r.object_id}: chi2/N {r.chi2_n:.3f}")


def nmf_main(argv=None):
    from .nmf import run

    ap = argparse.ArgumentParser(description="NMF of fitted line intensities in spectral space (template bases).")
    ap.add_argument("fits", nargs="+", help="fit pickles (package or prototype)")
    ap.add_argument("--out", default="nmf", help="output directory for nmf_basis_K*.npz")
    ap.add_argument("--fwhm", type=float, default=1500.0)
    ap.add_argument("--kmax", type=int, default=6)
    a = ap.parse_args(argv)
    run(a.fits, a.out, a.fwhm, a.kmax)


def compare_main(argv=None):
    import pickle

    from .plotting import compare_figure

    ap = argparse.ArgumentParser(description="Compare a package fit with a prototype fit of the same spectrum.")
    ap.add_argument("fit", help="package fit pickle")
    ap.add_argument("prototype", help="prototype fitopt_line5_<object>.pkl")
    ap.add_argument("out_pdf")
    a = ap.parse_args(argv)
    row = compare_figure(pickle.load(open(a.fit, "rb")), a.prototype, a.out_pdf)
    for k, v in row.items():
        print(f"{k}: {v}")


COMMANDS = {
    "build-linelist": build_linelist_main, "stream-vac": stream_vac_main, "select": select_main, "fetch": fetch_main,
    "fit": fit_main, "fit-batch": fit_batch_main, "nmf": nmf_main, "compare": compare_main,
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print("usage: python -m feii_template.cli {" + ",".join(COMMANDS) + "} ...")
        return 1
    COMMANDS[argv[0]](argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
