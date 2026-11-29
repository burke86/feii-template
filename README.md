# feii_template

An empirical, physically grounded Fe II (plus Ti II, Cr II, Fe III) emission model for quasar spectra, built by
forward-modeling atomic line lists against DESI spectra. The goal is a flexible replacement for the
Boroson & Green (1992) + UV templates (jaxqsofit) and the Bruhweiler & Verner (2008) template (jaxsedfit), able to
vary with excitation and ionization from object to object.

The running log of what was tried, the results and their physical interpretation is in [`NOTES.md`](NOTES.md).

## Model (current)

- **Line list.** Kurucz `gf2601` (Fe II, observed and predicted levels), `gf2201` (Ti II), `gf2401` (Cr II),
  `gf2602` (Fe III), 2000-6100 A, filtered by gf and level energies.
- **Line strengths.** I = A_species × P(upper term) × E(lower term) × gf / λ³ × exp(θ_multiplet): shared term
  populations and escape factors with per-multiplet deviations for Fe II. Parameters whose flux lies mostly
  outside the fitted pixels are tied to their species mean. Ti II and Cr II amplitudes are capped relative to Fe II.
- **Kinematics.** One (or two) kinematic zones with smoothly bounded widths; Fe III with its own width.
- **Other components.** Power law and Balmer continuum (fixed from a BG92 + UV fit of the same spectrum), the
  high-order Balmer series (H-epsilon to H50) with the broad H-beta profile and case-B ratios × one free factor,
  jaxsedfit-style Gaussian emission lines (Mg II as MgII_br + MgII_na, narrow Mg II capped).
- **Fitting.** JAX + optax: Adam then L-BFGS, warm starts and staged release of parameter groups. All
  metal and Balmer-series emission is rendered on a 10 km/s log-wavelength grid and broadened by FFT.

## Pipeline

| Step | Script |
|---|---|
| Fe II and other line lists (streamed from Kurucz, filtered) | `code/stream_lines.py` |
| Reference spectrum (DESI DR1 via SPARCL) | `code/fetch.py` |
| Wu & Shen (2026) DESI DR1 quasar catalog, streamed and filtered to a redshift slice | `code/stream_vac.py` |
| Sample selection: S/N, BAL, host, careful reddening cuts, EV1 grid | `code/select_bridge.py` |
| Sample spectra | `code/fetch_bridge.py` |
| Fit one spectrum (BG92 + UV or the line model; options via environment variables) | `code/fit_opt.py` |
| Batch over the sample, one fit at a time (resumable) | `code/run_bridge_batch.sh` |
| Plots: full decomposition, zoomed comparisons with per-species metals | `code/plot_full.py`, `code/plot_zoom.py` |

Data products go to `data/` and figures to `figures/` (both git-ignored; regenerate with the scripts).

## Notes

- Fits are memory-safe for a 16 GB machine when run one at a time (about 0.5-4 GB peak).
- `code/fit_opt.py` accumulated many environment-variable switches during the experiments; a refactor into a
  configurable module is planned once the bridge-sample batch is done.
