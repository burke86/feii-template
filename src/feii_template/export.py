"""Export the training results (learning fits of every slice, the bases and the K selection) into one HDF5 file.

The fit pickles hold about 5 MB per object, mostly the line keys (the same in every fit of a slice) and model parts
that can be rebuilt. The export keeps what the fit is: every fitted parameter, chi2 and the summary numbers, and
the metal spectrum, total model, composite-template Fe II, flux and error on the rest-frame pixels (float32),
about 150 KB per object. Any other model component can be re-rendered from the parameters and the spectrum.

Layout of ``training_results.h5``::

    attrs: created, n_objects
    /<slice>/line_keys                       line keys of the slice line list, stored once
    /<slice>/<object>/                       attrs: z, chi2, n, chi2_n, pass1_chi2_n, role (train / held_out / other),
                                             width_<key> (metal and broad H-beta FWHM, tie ratio)
        wave_rest, flux, err, metals, total, composite_feii    (float32 arrays on the rest pixels)
        line_flux                                              (per-line metal intensities, float32)
        feii_params/<name>, line_params/<name>, values/<name>  (fitted parameters, as saved)
    /basis/K<K>/<array>                      each basis npz (wave, basis, mean_weights, learned_range, ...)
    /kselect/summary_table                   validation/kselect/summary_table.txt as text

Parameter names containing "/" are stored with "|" instead.
"""
from __future__ import annotations

import datetime
import pickle
from pathlib import Path
from typing import Any

import numpy as np

_SPECTRA = ("wave_rest", "flux", "err")


def _name(key: str) -> str:
    return str(key).replace("/", "|")


def _write_dict(group, params: dict) -> None:
    for k, v in params.items():
        group.create_dataset(_name(k), data=np.asarray(v))


def _roles(root: Path, slice_name: str) -> dict[str, str]:
    import json

    path = root / "split.json"
    if not path.exists():
        return {}
    split = json.load(open(path))
    roles = {}
    for role in ("train", "held_out"):
        for obj in split.get(f"{slice_name}_{role}", []):
            roles[str(obj)] = role
    return roles


def write_fit(group, d: dict[str, Any], role: str = "other") -> None:
    """Write one learning fit (the dict a fit pickle holds) into an HDF5 group."""
    f32 = np.float32
    parts = d["parts"]
    for k in _SPECTRA:
        group.create_dataset(k, data=np.asarray(d[k], f32), compression="gzip")
    group.create_dataset("metals", data=np.asarray(parts["fe"], f32), compression="gzip")
    group.create_dataset("total", data=np.asarray(parts["total"], f32), compression="gzip")
    p1 = d.get("pass1") or {}
    if "parts" in p1 and "feii_builtin" in p1["parts"]:
        group.create_dataset("composite_feii", data=np.asarray(p1["parts"]["feii_builtin"], f32), compression="gzip")
    if d.get("line_flux") is not None:
        group.create_dataset("line_flux", data=np.asarray(d["line_flux"], f32), compression="gzip")
    for key in ("feii_params", "line_params", "values"):
        _write_dict(group.create_group(key), d.get(key) or {})
    a = group.attrs
    a["z"], a["chi2"], a["n"] = float(d["z"]), float(d["chi2"]), int(d["n"])
    a["chi2_n"] = float(d["chi2"]) / max(int(d["n"]), 1)
    if "chi2" in p1 and "n" in p1:
        a["pass1_chi2_n"] = float(p1["chi2"]) / max(int(p1["n"]), 1)
    a["role"] = role
    for k, v in ((d.get("logs") or {}).get("width") or {}).items():
        if isinstance(v, (int, float, np.floating, np.integer)) and v is not None:
            a[f"width_{k}"] = float(v)


def export_training(root: str | Path = "training", out: str | Path | None = None,
                    kselect_dir: str | Path = "validation/kselect", label: str = "learn") -> Path:
    """Write every ``<root>/<label>_<slice>/fit_<object>.pkl``, the bases and the K selection into one HDF5 file."""
    import h5py

    root = Path(root)
    out = Path(out) if out is not None else root / "training_results.h5"
    n = 0
    with h5py.File(out, "w") as h:
        h.attrs["created"] = datetime.datetime.now().isoformat(timespec="seconds")
        for sdir in sorted(root.glob(f"{label}_*")):
            fits = sorted(sdir.glob("fit_*.pkl"))
            if not fits:
                continue
            slice_name = sdir.name[len(label) + 1:]
            roles = _roles(root, slice_name)
            g = h.create_group(slice_name)
            for path in fits:
                d = pickle.load(open(path, "rb"))
                obj = path.stem.removeprefix("fit_")  # file names are unique within a slice
                if "line_keys" not in g and d.get("line_keys") is not None:
                    g.create_dataset("line_keys", data=np.char.encode(np.asarray(d["line_keys"], str), "utf-8"),
                                     compression="gzip")
                write_fit(g.create_group(_name(obj)), d, roles.get(obj, "other"))
                n += 1
            print(f"{slice_name}: {len(fits)} fits", flush=True)
        for path in sorted((root / "basis").glob("*.npz")):
            b = h.require_group("basis").create_group(path.stem.split("_")[-1] if path.stem.startswith("feii_basis_")
                                                      else path.stem)
            with np.load(path, allow_pickle=False) as z:
                for k in z.files:
                    arr = z[k]
                    if arr.dtype.kind == "U":
                        b.create_dataset(k, data=arr.astype(object), dtype=h5py.string_dtype())
                    else:
                        b.create_dataset(k, data=arr)
        table = Path(kselect_dir) / "summary_table.txt"
        if table.exists():
            h.require_group("kselect").create_dataset("summary_table", data=table.read_text(),
                                                      dtype=h5py.string_dtype())
        h.attrs["n_objects"] = n
    print(f"{n} fits -> {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out


def load_fit(path: str | Path, slice_name: str, object_id: str) -> dict[str, Any]:
    """Read one exported fit back as a dict (arrays, parameter dicts and the attributes)."""
    import h5py

    with h5py.File(path, "r") as h:
        g = h[slice_name][_name(object_id)]
        out: dict[str, Any] = dict(g.attrs)
        for k, v in g.items():
            if isinstance(v, h5py.Group):
                out[k] = {name.replace("|", "/"): np.asarray(x) for name, x in v.items()}
            else:
                out[k] = np.asarray(v)
        if "line_keys" in h[slice_name]:
            out["line_keys"] = np.char.decode(np.asarray(h[slice_name]["line_keys"]), "utf-8")
    return out
