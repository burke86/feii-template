"""Training helpers: slice settings, slice line lists, the training-fit list and the spectral basis."""
import json
import pickle

import numpy as np
import pytest

from feii_template import training as T
from feii_template.linelist import LineList


def _write_split(root, **lists):
    root.mkdir(parents=True, exist_ok=True)
    (root / "split.json").write_text(json.dumps(lists))


def test_slice_settings_and_linelist_stay_inside_the_grid(tmp_path):
    for name, sl in T.SLICES.items():
        s = T.slice_settings(name, root=tmp_path)
        if sl.rest_range is None:
            assert s.feii.line_list == "pruned"
            continue
        lo, hi = sl.rest_range
        assert s.rest_range == (lo, hi)
        assert s.feii.fit_range == (lo + 50.0, hi - 50.0)
        assert all(w in s.feii.window_lines for w in sl.extra_windows)
        ll = LineList.load(s.feii.line_list)
        assert ll.wave.min() > s.feii.grid_min and ll.wave.max() < s.feii.grid_max  # JAX scatter would wrap otherwise
        assert s.feii.width_tie_ratio == 0.75


def test_training_fits_use_only_training_objects_below_the_chi2_cut(tmp_path):
    _write_split(tmp_path, bridge_train=["a", "b"], bridge_held_out=["h"], sliceC_train=["c"])
    for sl, objs in (("bridge", ["a", "b", "h"]), ("sliceC", ["c"])):
        d = tmp_path / f"learn_{sl}"
        d.mkdir()
        with open(d / "summary.jsonl", "w") as fh:
            for o in objs:
                (d / f"fit_{o}.pkl").write_bytes(b"x")
                fh.write(json.dumps({"object": o, "chi2_n": 9.0 if o == "b" else 1.2}) + "\n")
    files = T.training_fits(tmp_path)
    assert sorted(p.split("/")[-1] for p in files) == ["fit_a.pkl", "fit_c.pkl"]


def test_kselect_objects_skip_known_bal_and_missing_spectra(tmp_path):
    _write_split(tmp_path, bridge_held_out=["h1", "h2", "h3"], sliceC_held_out=["c1", "bal"], known_bal=["bal"])
    spectra = tmp_path / "spectra"
    spectra.mkdir()
    for o in ("h1", "h3", "c1", "bal"):
        (spectra / f"{o}.pkl").write_bytes(b"x")
    names = [o for o, _ in T.kselect_objects(tmp_path, spectra, n_bridge=3)]
    assert names == ["h1", "h3", "c1"]


def test_spectral_basis_recovers_a_low_rank_set(tmp_path):
    pytest.importorskip("jaxsedfit")
    ll = LineList.load("pruned")
    keys = ll.keys
    rng = np.random.default_rng(0)
    fe = np.array([k.split("|")[1].startswith("FeII") for k in keys])
    comps = rng.random((2, len(keys))) * (rng.random((2, len(keys))) < 0.3)
    files = []
    for i in range(12):
        w = rng.random(2) + 0.2
        flux = w @ comps
        cov = (2300.0 + 300 * (i % 3), 5800.0 - 200 * (i % 2))
        path = tmp_path / f"fit_{i}.pkl"
        pickle.dump(dict(line_keys=keys, line_flux=flux, wave_rest=np.linspace(*cov, 100), object_id=f"o{i}"),
                    open(path, "wb"))
        files.append(str(path))
    info = T.build_spectral_basis(files, 2, tmp_path / "basis.npz", iters=300, restarts=1, min_coverage=6)
    assert info["relative_error"] < 0.05  # two true components
    d = np.load(tmp_path / "basis.npz")
    assert d["basis"].shape[0] == 2 and np.all(d["basis"] >= 0) and np.all(d["mean_weights"] == 1.0)
    assert d["learned_range"][0] > 2300 and d["learned_range"][1] < 5800
    assert fe.any()


def test_spectral_basis_is_zero_outside_the_learned_range(tmp_path):
    pytest.importorskip("jaxsedfit")
    keys = LineList.load("pruned").keys
    rng = np.random.default_rng(1)
    files = []
    for i in range(6):
        path = tmp_path / f"fit_{i}.pkl"
        pickle.dump(dict(line_keys=keys, line_flux=rng.random(len(keys)), wave_rest=np.linspace(2500.0, 5500.0, 50),
                         object_id=f"o{i}"), open(path, "wb"))
        files.append(str(path))
    T.build_spectral_basis(files, 2, tmp_path / "b.npz", iters=50, restarts=1, min_coverage=3)
    d = np.load(tmp_path / "b.npz")
    lo, hi = d["learned_range"]
    outside = (d["wave"] < lo) | (d["wave"] > hi)
    assert np.all(d["basis"][:, outside] == 0.0)
    assert "composite" not in str(d["provenance"]).split("(no template)")[0].lower()


def test_export_writes_one_file_and_reads_back(tmp_path):
    """feii-export puts every slice's fits, the bases and the K selection table into one HDF5 file."""
    import json
    import pickle

    pytest.importorskip("h5py")
    from feii_template.export import export_training, load_fit

    rng = np.random.default_rng(0)
    w = np.linspace(2000.0, 3000.0, 50)
    root = tmp_path / "training"
    for sl, objs in (("sliceC", ["b1", "b2"]), ("sliceD", ["b3"])):
        (root / f"learn_{sl}").mkdir(parents=True)
        for o in objs:
            d = dict(object_id=o, z=1.0, wave_rest=w, flux=rng.random(50), err=np.ones(50), chi2=100.0, n=50,
                     parts={"fe": rng.random(50), "total": rng.random(50)}, line_flux=rng.random(4),
                     line_keys=np.array(["a", "b", "c", "d"]),
                     feii_params={"log_amp": 1.0, "theta": rng.random(3)}, line_params={"log_fwhm_b": np.ones(2)},
                     values={"custom/x": rng.random(2)}, logs={"width": {"metal_fwhm_kms": 2000.0}},
                     pass1={"chi2": 200.0, "n": 50, "parts": {"feii_builtin": rng.random(50)}})
            pickle.dump(d, open(root / f"learn_{sl}" / f"fit_{o}.pkl", "wb"))
    json.dump({"sliceC_train": ["b1"], "sliceC_held_out": ["b2"]}, open(root / "split.json", "w"))
    (root / "basis").mkdir()
    np.savez(root / "basis" / "feii_basis_K3.npz", wave=w, basis=np.ones((4, 50)), provenance=np.array("test"))
    (tmp_path / "ks").mkdir()
    (tmp_path / "ks" / "summary_table.txt").write_text("table")
    out = export_training(root, kselect_dir=tmp_path / "ks")
    assert out == root / "training_results.h5"
    r = load_fit(out, "sliceC", "b2")
    assert r["role"] == "held_out" and r["chi2_n"] == pytest.approx(2.0) and r["pass1_chi2_n"] == pytest.approx(4.0)
    assert r["metals"].dtype == np.float32 and r["metals"].shape == (50,)
    assert "custom/x" in r["values"] and list(r["line_keys"]) == ["a", "b", "c", "d"]
    import h5py

    with h5py.File(out) as h:
        assert h.attrs["n_objects"] == 3 and "K3" in h["basis"] and "summary_table" in h["kselect"]
