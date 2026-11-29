"""DESI DR1 sample: stream the Wu & Shen (2026) quasar VAC, select objects, fetch spectra.

Ports of the prototype scripts ``code/stream_vac.py``, ``code/select_bridge.py``,
``code/select_bridge2.py`` and ``code/fetch_bridge.py`` with paths and limits as
arguments. The VAC (arXiv:2610.31416) is 3.3 GB compressed, so it is streamed and
filtered row by row and never stored.
"""
from __future__ import annotations

import pickle
import re
import urllib.request
import zlib
from pathlib import Path

import numpy as np

VAC_URL = "https://ariel.astro.illinois.edu/qsofit/DESI_DR1/desi_dr1_Sep26_z_final.fits.gz"
VAC_COLUMNS = [
    "SURVEY", "PROGRAM", "HEALPIX", "TARGETID", "OBJID", "RA", "DEC", "Z_SYS", "Z_FIT", "SN_RATIO_CONTI", "SNR_ALL_MEDIAN", "EBV",
    "CONTI_PARA", "FE_UV_EW", "FE_OPT_EW", "LOGL2500", "LOGL3000", "LOGL4200", "LOGL5100", "FRAC_HOST_4200", "FRAC_HOST_5100",
    "HBETA_BR", "HBETA_BR_ERR", "MGII_BR", "OIII5007", "HGAMMA", "HDELTA", "LOGLBOL", "LOGMBH", "LOGLLEDD_RATIO", "BAL_FLAG",
]
R_FEII_BINS = [0, 0.5, 1.0, 1.5, 2.5]
FWHM_BINS = [1000, 2000, 3500, 5000, 8000]


def stream_vac(out: str | Path, zlo: float = 0.6, zhi: float = 0.75, url: str = VAC_URL, columns=VAC_COLUMNS,
               chunk_rows: int = 20000) -> Path:
    """Stream the gzipped VAC, keep ``zlo < Z_SYS < zhi`` rows and ``columns``, write a FITS table."""
    from astropy.table import Table

    r = urllib.request.urlopen(url, timeout=300)
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    state = {"buf": b""}

    def fill(n):
        while len(state["buf"]) < n:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            state["buf"] += dec.decompress(chunk)

    fill(200000)
    buf = state["buf"]
    cards = [buf[i:i + 80].decode("ascii", "replace") for i in range(0, 200000, 80)]
    ends = [i for i, c in enumerate(cards) if c.startswith("END ")]
    data_start = ((ends[1] // 36) + 1) * 36 * 80
    th = cards[((ends[0] // 36) + 1) * 36: ends[1]]
    get = lambda key: int(next(c for c in th if c.startswith(key.ljust(8)))[10:30])
    rowlen, nrows = get("NAXIS1"), get("NAXIS2")
    names, forms = {}, {}
    for c in th:
        m = re.match(r"(TTYPE|TFORM)(\d+)\s*=\s*'([^']*)'", c)
        if m:
            (names if m.group(1) == "TTYPE" else forms)[int(m.group(2))] = m.group(3).strip()
    code = {"A": "S", "J": ">i4", "K": ">i8", "D": ">f8", "E": ">f4", "I": ">i2", "L": "S1", "B": "u1"}
    dt = []
    for i in sorted(names):
        m = re.match(r"(\d*)([A-Z])", forms[i])
        rep, cc = int(m.group(1) or 1), m.group(2)
        dt.append((names[i], f"S{rep}") if cc == "A" else ((names[i], code[cc], (rep,)) if rep > 1 else (names[i], code[cc])))
    dtype = np.dtype(dt)
    assert dtype.itemsize == rowlen, (dtype.itemsize, rowlen)
    state["buf"] = state["buf"][data_start:]
    out_rows, done = [], 0
    while done < nrows:
        n = min(chunk_rows, nrows - done)
        fill(n * rowlen)
        rows = np.frombuffer(state["buf"][:n * rowlen], dtype=dtype)
        state["buf"] = state["buf"][n * rowlen:]
        sel = (rows["Z_SYS"] > zlo) & (rows["Z_SYS"] < zhi)
        if sel.any():
            out_rows.append(np.array(rows[list(columns)][sel]))
        done += n
        if done % 200000 == 0:
            print(f"{done}/{nrows} rows, kept {sum(len(o) for o in out_rows)}", flush=True)
    t = Table(np.concatenate(out_rows))
    for c in ("SURVEY", "PROGRAM", "OBJID"):
        if c in t.colnames:
            t[c] = np.char.strip(np.char.decode(t[c]))
    t.write(out, overwrite=True)
    print(f"done: {len(t)} spectra at {zlo} < z < {zhi} written to {out}")
    return Path(out)


def _quality_cuts(t, log, snr_min=15.0, host_max=0.2, ebv_max=0.08):
    """Unique objects (highest S/N) passing the measurement, S/N, BAL, host, Galactic and reddening cuts."""
    o = np.lexsort((-t["SNR_ALL_MEDIAN"], t["TARGETID"]))
    t = t[o]
    _, first = np.unique(t["TARGETID"], return_index=True)
    t = t[first]
    log.append(f"{len(t)} unique objects")

    def cut(tab, mask, why):
        log.append(f"  {why}: {int(mask.sum())} of {len(tab)} kept")
        return tab[mask]

    hb = np.asarray(t["HBETA_BR"])
    t = cut(t, (hb[:, 4] > 0) & (hb[:, 3] > 0) & (np.asarray(t["FE_OPT_EW"])[:, 0] >= 0) & (t["LOGL3000"] > 0)
            & (t["LOGL5100"] > 0) & (t["LOGL2500"] > 0), "valid H-beta, Fe II and continuum measurements")
    t = cut(t, t["SNR_ALL_MEDIAN"] >= snr_min, f"median S/N per pixel >= {snr_min:g}")
    t = cut(t, t["BAL_FLAG"] != 1, "not flagged BAL (-1 = not evaluated at this redshift)")
    t = cut(t, t["FRAC_HOST_5100"] < host_max, f"host fraction at 5100 A < {host_max:g} (or -1)")
    t = cut(t, t["EBV"] < ebv_max, f"Galactic E(B-V) < {ebv_max:g}")
    a_opt = -1 - (t["LOGL5100"] - t["LOGL3000"]) / np.log10(5100 / 3000)
    a_uv = -1 - (t["LOGL3000"] - t["LOGL2500"]) / np.log10(3000 / 2500)
    h, e = np.histogram(a_opt, bins=np.arange(-2.0, 1.01, 0.05))
    peak = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])
    d = a_uv - a_opt
    dm = np.median(d)
    ds = 1.4826 * np.median(np.abs(d - dm))
    log.append(f"  alpha_nu(3000-5100) blue peak {peak:.2f}; cut at {peak - 0.3:.2f}; UV-optical curvature within 2.5 x {ds:.2f}")
    t = cut(t, (a_opt > peak - 0.3) & (np.abs(d - dm) < 2.5 * ds), "not reddened")
    t["R_FEII"] = np.asarray(t["FE_OPT_EW"])[:, 0] / np.asarray(t["HBETA_BR"])[:, 4]
    t["FWHM_HB"] = np.asarray(t["HBETA_BR"])[:, 3]
    t["ALPHA_NU"] = -1 - (t["LOGL5100"] - t["LOGL3000"]) / np.log10(5100 / 3000)
    return t


def _grid_pick(t, per_cell, log, extra_mask=None, label=""):
    rfe, fw = np.asarray(t["R_FEII"]), np.asarray(t["FWHM_HB"])
    snr = np.asarray(t["SNR_ALL_MEDIAN"])
    pick = []
    log.append(f"  EV1 grid {label}(rows R_FeII, columns FWHM H-beta): available / selected")
    for i in range(4):
        row = []
        for j in range(4):
            m = (rfe >= R_FEII_BINS[i]) & (rfe < R_FEII_BINS[i + 1]) & (fw >= FWHM_BINS[j]) & (fw < FWHM_BINS[j + 1])
            if extra_mask is not None:
                m &= extra_mask
            idx = np.where(m)[0]
            best = idx[np.argsort(-snr[idx])][:per_cell]
            pick += list(best)
            row.append(f"{len(idx):5d}/{len(best)}")
        log.append(f"    R {R_FEII_BINS[i]:.1f}-{R_FEII_BINS[i + 1]:.1f}: " + "  ".join(row))
    return pick


def select_sample(vac: str | Path, out: str | Path, per_cell: int = 3, exclude: str | Path | None = None,
                  luminosity_split: bool = False, log_path: str | Path | None = None):
    """Select quasars across the EV1 plane (R_FeII x broad H-beta FWHM grid).

    ``per_cell`` highest-S/N objects per grid cell (``select_bridge.py``: 3). With
    ``luminosity_split`` the grid is repeated below and above the median L5100 and
    objects in ``exclude`` (an earlier sample) are skipped (``select_bridge2.py``:
    4 per cell).
    """
    from astropy.table import Table

    t = Table.read(vac)
    log = [f"{len(t)} spectra in {vac}"]
    t = _quality_cuts(t, log)
    if exclude is not None:
        old = set(int(x) for x in Table.read(exclude)["TARGETID"])
        t = t[[int(x) not in old for x in t["TARGETID"]]]
        log.append(f"  excluding {len(old)} earlier objects: {len(t)} left")
    if luminosity_split:
        L = np.asarray(t["LOGL5100"])
        mid = np.median(L)
        pick = _grid_pick(t, per_cell, log, L < mid, label=f"log L5100 < {mid:.2f} ")
        pick += _grid_pick(t, per_cell, log, L >= mid, label=f"log L5100 >= {mid:.2f} ")
    else:
        pick = _grid_pick(t, per_cell, log)
    s = t[np.array(pick, dtype=int)]
    s.write(out, overwrite=True)
    log.append(f"selected {len(s)} objects; S/N {np.min(s['SNR_ALL_MEDIAN']):.0f}-{np.max(s['SNR_ALL_MEDIAN']):.0f}")
    print("\n".join(log))
    if log_path:
        Path(log_path).write_text("\n".join(log))
    return s


def fetch_spectra(sample: str | Path, outdir: str | Path, data_release: str = "DESI-DR1") -> int:
    """Download the sample's spectra from SPARCL (matching survey) as one pickle per object (``b<TARGETID>.pkl``)."""
    from astropy.table import Table
    from sparcl.client import SparclClient

    s = Table.read(sample)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    c = SparclClient()
    tids = [int(x) for x in s["TARGETID"]]
    found = c.find(outfields=["sparcl_id", "targetid", "survey", "redshift"],
                   constraints={"data_release": [data_release], "targetid": tids}, limit=max(1000, 2 * len(tids)))
    recs = found.records
    print(len(recs), "SPARCL records for", len(tids), "targets")
    want = {}
    for row in s:
        m = [r for r in recs if int(r["targetid"]) == int(row["TARGETID"]) and r.get("survey") == row["SURVEY"]]
        if not m:
            m = [r for r in recs if int(r["targetid"]) == int(row["TARGETID"])]
        if m:
            want[m[0]["sparcl_id"]] = row
    res = c.retrieve(uuid_list=list(want), include=["sparcl_id", "targetid", "redshift", "flux", "wavelength", "ivar"],
                     dataset_list=[data_release])
    for r in res.records:
        row = want[r["sparcl_id"]]
        name = f"b{int(row['TARGETID'])}"
        extra = {k: float(row[k]) for k in ("R_FEII", "FWHM_HB", "SNR_ALL_MEDIAN") if k in row.colnames}
        with open(outdir / f"{name}.pkl", "wb") as fh:
            pickle.dump(dict(id=r["sparcl_id"], targetid=int(row["TARGETID"]), z=float(row["Z_SYS"]),
                             z_pipeline=float(r["redshift"]), wave=np.asarray(r["wavelength"]), flux=np.asarray(r["flux"]),
                             ivar=np.asarray(r["ivar"]), **extra), fh)
    print("saved", len(res.records), "spectra to", outdir)
    return len(res.records)
