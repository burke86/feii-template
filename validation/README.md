# Validation against the prototype's run-5 fits

`python tools/validate.py --init reference` fits four bridge-sample objects with the package defaults (two-pass
continuum, learning mode, warm start from the shipped reference fit, FAST_PARAMS masks from that warm start). All four
run in one call to `fit_spectra`, so each pass compiles once. They are compared with the prototype's saved fits
(`data/fitopt_line5_<object>.pkl`). The pixels are identical (same selection and outlier clipping, same N). χ² uses the
quoted DESI errors (no jitter) in both. Total run time 15 minutes for the four objects on a 2-thread XLA budget, peak
memory 2.5 GB.

| Object | Prototype χ²/N | Package χ²/N | 5000-5500 Å prototype / package | Pass 1 (template) χ²/N, edge masked | Prototype BG92 χ²/N | Optical metal flux 4400-5500 Å prototype / package | UV metal flux 2250-3500 Å prototype / package | Ti II / Fe II (both at the 0.2 cap) |
|---|---|---|---|---|---|---|---|---|
| 09d2a2d9 | 1.711 | 1.745 | 1.80 / 1.90 | 2.24 | 2.35 | 4096 / 3936 | 6384 / 5036 | 0.200 / 0.199 |
| b39627515433587585 | 1.354 | 1.341 | 1.36 / 1.19 | 1.46 | 1.62 | 4012 / 2412 | 4786 / 3920 | 0.196 / 0.197 |
| b39627631330591984 | 1.125 | 1.100 | 1.29 / 1.14 | 1.22 | 1.29 | 3424 / 3645 | 5878 / 5533 | 0.200 / 0.195 |
| b39627323707753418 | 1.795 | 1.589 | 1.66 / 1.59 | 2.09 | 3.26 | 682 / 826 | 2846 / 2872 | 0.200 / 0.197 |

Fluxes are in 1e-17 erg s^-1 cm^-2 (prototype rest-frame units).

Figures (PDF, jaxsedfit style): `figures/compare_reference_<object>.pdf` (data with both models, residuals, metal
component of both with the package's per-species parts, zooms on Mg II and 4300-5500 Å) and
`figures/components_reference_<object>.pdf` (package decomposition).

## Differences and their causes

- **Fit quality.** The package fits as well as the prototype or better in three objects. It is 2% worse for the
  reference object 09d2a2d9, mostly at 5000-5500 Å (1.90 against 1.80). Pass 1 (jaxsedfit with its Fe II template)
  beats the prototype's BG92 + UV fit in every object.
- **Continuum.** The continuum differs by design: jaxsedfit's host galaxy, power-law disk and GRAHSP Balmer continuum
  (free optical depth and width) replace the prototype's power law and fixed-shape Balmer continuum. The jaxsedfit
  Balmer continuum extends redward of 3646 Å and the optical continuum sits higher. The metal pseudo-continuum is
  therefore smaller in b39627515433587585 (optical metal flux 0.60 x the prototype) and in the UV of 09d2a2d9
  (0.79 x). The blend structure is the same (see the figures).
- **Emission lines.** jaxsedfit's narrow-line table ([O III] cores and wings, narrow H-gamma and H-delta, pooled
  narrow kinematics) replaces the prototype's narrow lines. Narrow Mg II has its own width, bounded at 2500 km/s.
  Without that bound it ran to 5,000-8,000 km/s in two objects in a first run.
- **Free parameters.** With the reference warm start, the FAST_PARAMS rule frees 76 multiplets, 108 upper and 84 lower
  terms (the prototype's per-object warm starts freed about 100 / 170 / 120).
- **Shared caveats.** As in the prototype, Ti II sits at the 0.2 rendered-flux cap in every object and the metal FWHM
  reaches the 5000 km/s bound in three of the four objects. The broad Mg II width scale of 09d2a2d9 ran to 2.3
  (prototype 1.3; prior 1 ± 0.25 in ln).
