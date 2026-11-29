# Training the Fe II basis

This guide covers the learning runs that produce the K-component Fe II basis that jaxsedfit fits. In jaxsedfit
the whole metal blend (Fe II, Fe III, Ti II and Cr II) is called the "Fe II" template.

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
pip install "jaxsedfit @ git+https://github.com/burke86/jaxsedfit.git@agent/feii-basis"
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

```bash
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
| `sliceC` | 0.90-1.30 | 1580-5150 | C IV, He II 1640, O III] 1663, N III], Si II 1817, Al III, Si III], C III] |
| `sliceD` | 1.50-2.20 | 1160-3900 | Ly-alpha, N V, Si IV + O IV], and the slice C lines |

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

## 7. Round 1 status (2026-11-29)

- Learning fits done: bridge (66) and slice C (37). Slices B, A and D are running with `tools/overnight3.sh`, which
  then builds bases into `training/basis/feii_desi_nmf_spectral_K<K>.npz` and runs a K selection into
  `validation/kselect_K<K>/`. Those two output names come from the older scripts. The commands above use
  `training/basis/feii_basis_K<K>.npz` and `validation/kselect/`.
- `tools/overnight3.sh`, `train_batch.py`, `training_fit_list.py`, `build_spectral_basis.py`, `kselect_args.py`,
  `basis_validate.py` and `plot_basis_validate.py` are the scripts of that run. They will move to `tools/legacy/`
  once it finishes; use the commands above instead.
- The running log of decisions and results is `NOTES.md` in the prototype repository (`main` branch).
