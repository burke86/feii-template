# Training the Fe II basis

This guide covers the learning runs that produce the K-component Fe II basis that jaxsedfit fits. In jaxsedfit
the whole metal blend (Fe II, Fe III, Ti II, Cr II and Ni II) is called the "Fe II" template.

The pipeline has three steps. Each step is one command, and each step skips work that is already done, so a
run can be stopped and restarted at any time.

1. **Learning fits** (`feii-train`). The full line model (term strengths from the Kurucz line list) is fitted to
   each spectrum of one redshift slice.
2. **Basis** (`feii-basis`). The training fits' metal spectra are factorized (masked NMF) into K basis spectra.
3. **K selection** (`feii-kselect`). Held-out spectra are fitted in plain jaxsedfit with the old composite template
   and with each basis, to choose K and to check that the basis beats the composite.

## 1. Setup

```bash
python3.12 -m venv ~/venvs/feii && source ~/venvs/feii/bin/activate
git clone -b agent/jaxsedfit-package https://github.com/burke86/feii-template.git && cd feii-template
pip install -e ".[desi,test]"
# jaxsedfit with the Fe II basis option (branch agent/feii-basis), installed over the version pip pulled in:
pip install --force-reinstall --no-deps "jaxsedfit @ git+https://github.com/burke86/jaxsedfit.git@agent/feii-basis"
# DSPS SSP library for jaxsedfit's host-galaxy model (about 60 MB):
curl -L -o tempdata.h5 https://portal.nersc.gov/project/hacc/aphearin/DSPS_data/ssp_data_continuum_fsps_v3.2_lgmet_age.h5
```

Download the spectra (DESI DR1 through SPARCL, about 300 KB each, one pickle per object). The sample tables are in
`training/samples/`:

```bash
for t in training/samples/*_sample*.fits; do feii-fetch $t spectra/; done
```

Check the install with `pytest -q tests/test_training.py` (a few seconds).

## 2. Run everything

**Start from empty fit directories.** The steps skip objects whose fit already exists, so fits from an older version
of the code would be reused. Move any old results aside first:

```bash
mkdir -p old_runs && mv training/learn_* training/basis validation/kselect old_runs/ 2>/dev/null
tools/run_training.sh
```

That runs, in order, the learning fits of every slice, the bases for K = 3, 4 and 6, and the K selection. Progress
goes to `training/run_training.log`. Settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `FEII_SPECTRA` | `spectra` | directory of the spectrum pickles |
| `DSPS_SSP_FN` | `tempdata.h5` | DSPS SSP library for jaxsedfit's host model |
| `SLICES` | `bridge sliceA sliceB sliceC sliceD` | slices to fit |
| `KS` | `3 4 6` | basis sizes to build and test |
| `TIE` | `0.75` | tie of the metal FWHM to the broad H-beta FWHM (`0` turns it off) |

**Time and memory.** A learning fit takes about 4-5 minutes (longer in slice D, which has about twice as many lines),
and a jaxsedfit fit about 2.5 minutes. A full run of the five slices (about 220 objects) is roughly 18 hours of
learning fits plus about 4 hours of K selection. A fitting process peaks at 2.5-4 GB. On a 16 GB laptop run only one
fitting process at a time; `run_training.sh` already does, and keeps JAX to 2 threads.

## 3. The steps one by one

```bash
feii-train sliceB                      # training + held-out objects of slice B
feii-basis --k 3 4 6                   # bases from all training fits so far
feii-kselect --k 3 4 6 --extra SDSSJ014942=path/to/J014942.pkl:sdss
```

The slices are defined in `src/feii_template/training.py` (`SLICES`):

| Slice | z | Rest range fitted (Å) | Strong lines added to the window rule |
|---|---|---|---|
| `sliceA` | 0.05-0.25 | 2900-9250 | H-alpha, O I 8446, Ca II triplet |
| `sliceB` | 0.25-0.45 | 2510-7840 | H-alpha |
| `bridge` | 0.60-0.75 | 2200-5900 | (package default: Mg II, H-beta, H-gamma, H-delta, He II 4686) |
| `sliceC` | 0.90-1.30 | 1580-5150 | C IV, C III] |
| `sliceD` | 1.50-2.20 | 1230-3900 | Ly-alpha, N V, Si IV + O IV], C IV, C III] |

Only strong lines get windows (windows on weak lines suppressed real Fe II and Ni II). Windows are +-5000 km/s, and
+-10,000 km/s for the broad UV lines (Ly-alpha, N V, Si IV, C IV, C III]). The metal lines inside a window are a
prediction, not a fit: they pass no gradient, and they use their species' mean term strengths, so the data under a
strong line can never move the metal model. Term and multiplet deviations are bounded to about a factor of 20
(`term_bound`). See `FeIIModelConfig` in `src/feii_template/config.py`.

Which objects belong to which slice, and which are held out, is in `training/split.json` (keys `<slice>_train`,
`<slice>_held_out`, and `known_bal` for BAL quasars found after selection; `bridge_extra_unused` lists 90 more
bridge objects that were selected but are not used, to keep the slices balanced). Held-out objects are fitted
in step 1 but never enter the basis.

## 4. Outputs and how to read them

| Path | Contents |
|---|---|
| `training/learn_<slice>/fit_<object>.pkl` | one learning fit (model parts, line intensities, parameters) |
| `training/learn_<slice>/summary.jsonl` | one line per fit: chi2/N, chi2/N of the composite-template pass (`pass1_chi2_n`), metal and H-beta FWHM, broad H-gamma/H-beta and H-delta/H-beta |
| `training/basis/feii_basis_K<K>.npz` | basis for jaxsedfit: `wave`, `basis` (K + 1, n), `mean_weights`, `learned_range`, `provenance` |
| `validation/kselect/summary_table.txt` | chi2/N per held-out object: composite and each K, overall and in the UV Fe II (2200-3500 Å), Balmer-edge (3550-3950 Å) and optical Fe II (4400-5500 Å) windows |
| `validation/kselect/K<K>/figures/<object>.pdf` | data, both models, both Fe II components and both residuals |
| `training/training_results.h5` | everything above except the figures, in one file (`feii-export`; layout in `src/feii_template/export.py`) |

**What to check.**

- *Learning fits.* `chi2_n` should be below `pass1_chi2_n` (the line model beats the composite in every bridge and
  slice C fit so far). Fits with `chi2_n` above 3.5 are left out of the basis automatically; look at them, since so far
  they have been BAL quasars or very high S/N strong-iron spectra. Add newly found BAL quasars to `known_bal`.
- *Basis.* `feii-basis` prints the relative NMF error and the learned rest range. No template enters the basis:
  outside the learned range the "Fe II" is zero (with a 100 Å taper at the edges), so the learned range should cover
  every rest wavelength where Fe II matters. The only link to the old composite is the amplitude convention (the summed
  basis has the composite's mean over 4434-4684 Å, so `feii_norm` keeps its meaning).
- *K selection.* Choose the smallest K that beats the composite overall and in the Fe II windows on most held-out
  objects. Watch the optical window (4400-5500 Å), which is where the first basis was weakest.

To use a basis in jaxsedfit:

```python
import numpy as np
from jaxsedfit.config import FeIITemplate

B = np.load("training/basis/feii_basis_K4.npz")
cfg.agn.feii_template = FeIITemplate(name="desi_nmf", wave=B["wave"], basis=B["basis"],
                                     mean_weights=B["mean_weights"], wavelength_unit="angstrom")
```

## 5. Adding objects or a slice

- *More objects in a slice.* Add their names (`b<TARGETID>`) to `<slice>_train` (or `_held_out`) in
  `training/split.json`, put their pickles in `spectra/`, and rerun `feii-train <slice>`. Only the new objects are fitted.
- *A new slice.* Add an entry to `SLICES` in `src/feii_template/training.py` (redshift range, rest range, strong lines
  for the window rule). The slice line list is cut automatically from the shipped 1150-9300 Å list. The sample
  selection scripts used for slices A-D (streaming the Wu & Shen 2026 VAC, an EV1-style grid, and a BAL trough
  screen) are in the prototype repository: `code/stream_vac_slices.py`, `code/select_slices.py`,
  `code/fetch_slices.py`, `code/bal_screen.py`.

## 6. Known issues

- **Optical Fe II.** The first K = 3 basis (bridge + slice C only) beat the composite in 4 of 6 held-out objects overall
  and in the UV and Balmer-edge windows, but was still weaker than the composite at 4400-5500 Å. Likely causes are
  K too small and the training fits' very broad H-beta component taking part of the smooth Fe II floor.
- **Very broad component.** In some objects the very broad H-beta-shaped component runs to FWHM 30,000 km/s or more
  and acts as a smooth continuum at 3650-4500 Å. Its broad H-delta and He II 4686 fluxes are then meaningless. The
  metals do not take this flux, so the basis is not affected.
- **Learned-range edges.** The basis tapers to zero at the edges of the learned range. With slices A-D the range
  should reach about 1140-9280 Å; with fewer slices some Fe II is missing near the edges.
- **Slice A host light.** Slice A objects have no host decomposition in the catalog; check the host component in their fits.

## 7. Sending results back

`tools/run_training.sh` ends with `feii-export`, which writes every learning fit of every slice (all fitted
parameters, chi2, and the metal spectrum and total model on the rest-frame pixels), the bases and the K-selection
table into one file, `training/training_results.h5` (a few tens of MB). Please send two files:

- `training/training_results.h5`
- `training/run_training.log`

If the run stopped early, run `feii-export` by hand first. Keep the fit pickles in `training/learn_*/` until we have
checked the results, in case we need one.

## 8. Round 2 changes (2026-11-30)

Round 1 bases put large spurious components on Ly-alpha, N V, Si IV and C IV, because the metals absorbed strong-line
flux. Round 2 changes: metal lines under strong lines are predicted (no gradient, species-mean terms), the broad UV
lines get +-10,000 km/s windows, term deviations are bounded, Ni II is in the line list, slice D starts at 1230 Å,
and jaxsedfit's line table has broad Al II 1671 with broad He II 1640 untied from broad O III] 1663. The running log
of decisions and results is `NOTES.md` in the prototype repository (`main` branch).

## 9. Round 2 results and open issues (2026-11-30)

The round 2 run (feii-template f54041a, jaxsedfit 2c58f9d) fixed the round 1 far-UV blow-up. Its bases are in use for
test fits over about 2000-4000 Å only, with the issues below still open. Figures of the bases and the learning fits
against jaxsedfit's composite come from `tools/plot_basis_vs_composite.py <run dir> [--ref <round 1 run dir>]`.

- **Optical Fe II is suppressed by the species-mean window rule.** In the bridge and slice B, the windows at H-delta,
  H-gamma, He II 4686 and H-beta hold most of the strong optical Fe II (multiplets 37, 38 and 42). The species-mean
  rule predicts those lines from the mean term deviation of all Fe II terms (up + lo about -2 to -3.5). The optical
  lines come from low-lying levels whose own terms sit far above that mean. Evaluated on the round 2 parameters, the
  predicted window Fe II is about 2e-4 of the own-term value in most bridge objects and 0.002-0.01 in slice B. Under
  the Mg II window the factor is 0.05-0.4. The learned metals are therefore near zero at about 3800-4450 Å and
  4650-4950 Å, and the basis carries about a third of the composite's 4434-4684 Å Fe II. In K selection no basis beats
  the composite at 4400-5500 Å (2-5 of 20 objects, median chi2/N 1.35-1.48 x the composite). With
  `window_terms="hybrid"` every optical window line keeps its own terms (hybrid equals own for all bridge and slice B
  objects), so hybrid is the candidate fix. It needs a refit of a bridge object and a slice D object before round 3.
- **The basis normalization is biased.** jaxsedfit scales a basis to the composite's mean over 4434-4684 Å, the band
  the suppression hits. With these bases the fitted Fe II amplitude and any optical-to-UV Fe II ratio are biased.
- **Spikes at the edges of the wide UV windows.** Components peak at 1333-1353, 1448-1457, 1497 and 1841-1843 Å, the
  edges of the +-10,000 km/s Si IV, C IV and C III] windows, with peaks up to 1e5-1e6 times the normalization-band
  value. Metal lines just outside the windows still absorb the broad-line wings. In K = 4, components 1-3 are almost
  pure far-UV. Candidate fixes are masking about +-1000 km/s outside each wide window in the basis fit
  (`line_mask_kms`) or tapering the window edges. Do not trust the basis below about 1600 Å.
- **Mg II wings.** The learned Fe II at about 2850-2900 Å is below the composite (broad Mg II takes the wing flux, see
  NOTES.md). Deferred until more objects are fitted.
- **The end-to-end test cannot catch window-rule bugs.** `tests/test_fit.py::test_tiny_end_to_end_fit` makes its
  synthetic truth with the same window rule as the fit. A test should compare the default-rule window Fe II with the
  own-term window Fe II for reference parameters on the bridge line list.
- **Slice A.** Three objects have pass 1 chi2/N of 30-60 and almost no composite Fe II. 16 of 36 slice A fits have
  chi2/N > 3.5 (missing host decomposition, as in round 1).
