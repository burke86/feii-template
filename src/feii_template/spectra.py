"""Spectrum loading and pixel selection.

Spectra are stored one per pickle (as written by ``feii-fetch``) with ``wave``
(observed vacuum Å), ``flux`` (1e-17 erg s^-1 cm^-2 Å^-1), ``ivar`` and ``z``.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from .component import flambda_to_mjy
from .config import FitSettings


@dataclass
class Spectrum:
    """Selected pixels of one spectrum.

    ``wave_obs`` in Å, ``flux`` and ``err`` in 1e-17 erg s^-1 cm^-2 Å^-1 (observed
    frame); ``flux_mjy`` and ``err_mjy`` in mJy. ``rest_flux`` and ``rest_err`` are
    the prototype's rest-frame convention (x (1 + z)).
    """

    object_id: str
    z: float
    wave_obs: np.ndarray
    flux: np.ndarray
    err: np.ndarray

    @property
    def wave_rest(self):
        return self.wave_obs / (1 + self.z)

    @property
    def flux_mjy(self):
        return flambda_to_mjy(self.wave_obs, self.flux)

    @property
    def err_mjy(self):
        return flambda_to_mjy(self.wave_obs, self.err)

    @property
    def rest_flux(self):
        return self.flux * (1 + self.z)

    @property
    def rest_err(self):
        return self.err * (1 + self.z)

    @property
    def package_flux(self):
        """Flux in the component's F units: (1 + z)^2 f_lambda,obs."""
        return self.flux * (1 + self.z) ** 2

    @property
    def package_err(self):
        return self.err * (1 + self.z) ** 2


def load_raw(path: str | Path) -> dict:
    """Read a spectrum pickle (``wave``, ``flux``, ``ivar``, ``z``)."""
    return pickle.load(open(path, "rb"))


def select_pixels(raw: dict, settings: FitSettings | None = None, object_id: str | None = None) -> Spectrum:
    """Select the fitted pixels as the prototype did.

    Keeps pixels with ivar > 0 inside ``settings.rest_range`` (optionally without
    3550-3950 Å), then drops pixels more than ``clip_sigma`` sigma from a 31-pixel
    running median (skipped for spectra flagged ``synthetic``).
    """
    s = settings or FitSettings()
    z = float(raw["z"])
    wave, flux, ivar = (np.asarray(raw[k], float) for k in ("wave", "flux", "ivar"))
    rw = wave / (1 + z)
    lo, hi = s.rest_range
    m = (ivar > 0) & (rw > lo) & (rw < hi)
    if not s.fit_balmer_edge:
        m &= ~((rw > 3550) & (rw < 3950))
    w, y, iv = wave[m], flux[m], ivar[m]
    sig = 1 / np.sqrt(iv)
    if not raw.get("synthetic", False) and s.clip_sigma > 0:
        # The prototype filtered in its rest-frame units (x (1 + z) on both flux and sigma).
        yr, sr = y * (1 + z), sig * (1 + z)
        good = np.abs(yr - median_filter(yr, 31)) < s.clip_sigma * sr
        w, y, sig = w[good], y[good], sig[good]
    return Spectrum(object_id=str(object_id or raw.get("id", "object")), z=z, wave_obs=w, flux=y, err=sig)


def load_spectrum(path: str | Path, settings: FitSettings | None = None) -> Spectrum:
    """Load a spectrum pickle and select its fitted pixels."""
    path = Path(path)
    return select_pixels(load_raw(path), settings, object_id=path.stem)
