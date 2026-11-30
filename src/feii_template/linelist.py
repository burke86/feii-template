"""Atomic line lists: the shipped Kurucz list, its index structures, and the builder.

The package ships ``data/linelist.npz`` with the Fe II, Ti II, Cr II and Fe III lines
between 2000 and 6100 Å (vacuum) that the prototype used, plus a flag for the
prototype's pruned list (the lines carrying 99.9% of each species' flux in seven
early fits). :func:`build_linelist` regenerates the list from the Kurucz files.

Each line belongs to a multiplet labelled ``"<species>:<lower term>-<species>:<upper term>"``.
Lines whose upper level is a predicted Kurucz level are grouped by 0.25 eV
upper-energy bins (``pred<energy>``).
"""
from __future__ import annotations

import gzip
import io
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

KURUCZ_URLS = {
    "FeII": "http://kurucz.harvard.edu/atoms/2601/gf2601.lines",
    "TiII": "http://kurucz.harvard.edu/atoms/2201/gf2201.pos",
    "CrII": "http://kurucz.harvard.edu/atoms/2401/gf2401.pos",
    "FeIII": "http://kurucz.harvard.edu/atoms/2602/gf2602.pos",
    "NiII": "http://kurucz.harvard.edu/atoms/2801/gf2801.pos",
}
SPECIES_ORDER = ("FeII", "TiII", "CrII", "FeIII", "NiII")


def data_path(name: str) -> Path:
    """Return the path of a data file shipped with the package."""
    return Path(str(resources.files("feii_template") / "data" / name))


@dataclass
class LineList:
    """A metal line list with the index arrays used by the line model.

    Attributes
    ----------
    wave : numpy.ndarray
        Vacuum rest wavelengths (Å).
    loggf : numpy.ndarray
        log10 of the oscillator strength times the lower-level statistical weight.
    elo, eup : numpy.ndarray
        Lower and upper level energies (eV).
    mult : numpy.ndarray
        Multiplet labels ``"<species>:<lower term>-<species>:<upper term>"``.
    """

    wave: np.ndarray
    loggf: np.ndarray
    elo: np.ndarray
    eup: np.ndarray
    mult: np.ndarray

    def __post_init__(self):
        self.wave = np.asarray(self.wave, dtype=np.float64)
        self.loggf = np.asarray(self.loggf, dtype=np.float64)
        self.mult = np.asarray(self.mult).astype(str)
        spec = np.array([m.split(":")[0] for m in self.mult])
        self.species_names, self.species_index = np.unique(spec, return_inverse=True)
        lo = np.array([m.split("-")[0] for m in self.mult])
        up = np.array([m.split("-", 1)[1] for m in self.mult])
        self.lo_names, self.lo_index = np.unique(lo, return_inverse=True)
        self.up_names, self.up_index = np.unique(up, return_inverse=True)
        self.is_fe = spec == "FeII"
        # Per-multiplet deviations exist for Fe II only; every other line maps to "other".
        self.mult_names, self.mult_index = np.unique(np.where(self.is_fe, self.mult, "other"), return_inverse=True)
        self.up_species = np.array([list(self.species_names).index(u.split(":")[0]) for u in self.up_names])
        self.lo_species = np.array([list(self.species_names).index(u.split(":")[0]) for u in self.lo_names])
        self.species = spec

    def __len__(self) -> int:
        return len(self.wave)

    @property
    def keys(self) -> np.ndarray:
        """Line identifiers ``"<wave:.3f>|<multiplet>"`` (the prototype's line keys)."""
        return np.array([f"{w:.3f}|{m}" for w, m in zip(self.wave, self.mult)])

    def species_mask(self, name: str) -> np.ndarray:
        """Boolean mask of the lines of one species (e.g. ``"TiII"``)."""
        return self.species == name

    @classmethod
    def load(cls, which: str = "pruned") -> "LineList":
        """Load the shipped list (``"pruned"`` or ``"full"``) or an ``.npz`` file."""
        if which in ("pruned", "full"):
            d = np.load(data_path("linelist.npz"))
            keep = d["pruned"] if which == "pruned" else np.ones(len(d["wave"]), bool)
            mult = d["mult_names"][d["mult_index"]]
            return cls(d["wave"][keep], d["loggf"][keep], d["elo"][keep], d["eup"][keep], mult[keep])
        d = np.load(which)
        mult = d["mult_names"][d["mult_index"]] if "mult_index" in d.files else d["mult"]
        keep = d["pruned"] if "pruned" in d.files else np.ones(len(d["wave"]), bool)
        return cls(d["wave"][keep], d["loggf"][keep], d["elo"][keep], d["eup"][keep], mult[keep])


def _air_to_vac(w):
    s2 = (1e4 / w) ** 2
    return w * (1 + 8.336624212083e-5 + 2.408926869968e-2 / (1.301065924522e2 - s2) + 1.599740894897e-4 / (3.892568793293e1 - s2))


def parse_kurucz(stream, species: str, gf_min: float = -4.0, elo_max: float = 9.0, eup_extra: float = 5.5,
                 wave_min: float = 2000.0, wave_max: float = 6100.0) -> dict[str, np.ndarray]:
    """Parse a Kurucz ``gf*.lines`` or ``gf*.pos`` file into line arrays.

    Keeps vacuum wavelengths between ``wave_min`` and ``wave_max``, log gf above
    ``gf_min``, E_low below ``elo_max`` and E_up below ``elo_max + eup_extra`` (eV).
    Air wavelengths above 2000 Å are converted to vacuum. This is the parser of the
    prototype's ``code/stream_lines.py``.
    """
    W, G, EL, EU, ML, PR = [], [], [], [], [], []
    for line in stream:
        if isinstance(line, bytes):
            line = line.decode("ascii", "replace")
        if len(line) < 80:
            continue
        try:
            wl = float(line[0:11]) * 10.0
        except ValueError:
            continue
        if wl > wave_max + 50:
            break
        if wl < wave_min - 10:
            continue
        gf = float(line[11:18])
        if gf <= gf_min:
            continue
        e1, e2 = float(line[24:36]), float(line[52:64])
        l1, l2 = line[41:52].strip(), line[69:80].strip()
        (elo, llo), (eup, lup) = sorted([(e1, l1), (e2, l2)], key=lambda t: abs(t[0]))
        elo_ev, eup_ev = abs(elo) / 8065.54, abs(eup) / 8065.54
        if elo_ev >= elo_max or eup_ev >= elo_max + eup_extra:
            continue
        wv = _air_to_vac(wl) if wl > 2000 else wl
        if not (wave_min < wv < wave_max):
            continue
        lo_t = llo.split()[-1] if llo else "?"
        up_t = "pred%.2f" % (np.floor(eup_ev / 0.25) * 0.25) if eup < 0 else (lup.split()[-1] if lup else "?")
        W.append(wv); G.append(gf); EL.append(elo_ev); EU.append(eup_ev)
        ML.append(f"{species}:{lo_t}-{species}:{up_t}"); PR.append((elo < 0) or (eup < 0))
    return dict(wave=np.array(W), loggf=np.array(G), elo=np.array(EL), eup=np.array(EU), mult=np.array(ML),
                predicted=np.array(PR, bool))


def _open_url(url: str):
    raw = urllib.request.urlopen(url, timeout=600).read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return io.StringIO(raw.decode("ascii", "replace"))


def build_linelist(out: str | Path, sources: dict[str, str] | None = None, prune_keys: str | Path | None = None,
                   gf_min: float = -4.0, elo_max: float = 9.0) -> Path:
    """Build a line-list ``.npz`` from the Kurucz files (URLs or local paths).

    Parameters
    ----------
    out : path
        Output ``.npz`` file, readable by ``LineList.load(path)``.
    sources : dict, optional
        Species name -> URL or local file. Defaults to :data:`KURUCZ_URLS`.
    prune_keys : path, optional
        An ``.npz`` with ``keys`` (``"wave|multiplet"`` strings) of the lines to flag
        as pruned. By default the flags of the shipped list are reused.
    """
    sources = dict(KURUCZ_URLS if sources is None else sources)
    parts = []
    for sp in SPECIES_ORDER:
        if sp not in sources:
            continue
        src = sources[sp]
        stream = _open_url(src) if str(src).startswith("http") else (
            gzip.open(src, "rt") if str(src).endswith(".gz") else open(src))
        parts.append(parse_kurucz(stream, sp, gf_min=gf_min, elo_max=elo_max))
        print(f"{sp}: {len(parts[-1]['wave'])} lines")
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keys = np.array([f"{w:.3f}|{m}" for w, m in zip(cat["wave"], cat["mult"])])
    if prune_keys is None:
        shipped = LineList.load("pruned")
        keep = set(shipped.keys.tolist())
    else:
        keep = set(np.load(prune_keys)["keys"].tolist())
    pruned = np.array([k in keep for k in keys])
    mult_names, mult_index = np.unique(cat["mult"], return_inverse=True)
    out = Path(out)
    np.savez_compressed(out, wave=cat["wave"], loggf=cat["loggf"], elo=cat["elo"].astype(np.float32),
                        eup=cat["eup"].astype(np.float32), mult_names=mult_names, mult_index=mult_index.astype(np.int32),
                        predicted=cat["predicted"], pruned=pruned)
    print(f"wrote {out}: {len(keys)} lines, {pruned.sum()} flagged as pruned")
    return out
