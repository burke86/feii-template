# feii_template

An empirical, physically grounded Fe II (plus Ti II, Cr II, Fe III) emission model for quasar spectra, built by
forward-modeling atomic line lists against DESI spectra. The goal is a flexible replacement for the
Boroson & Green (1992) + UV templates (jaxqsofit) and the Bruhweiler & Verner (2008) template (jaxsedfit), able to
vary with excitation and ionization from object to object.

This repository holds two things:

- **`src/feii_template`**: a pip-installable package that runs the model as a custom component inside
  [jaxsedfit](https://github.com/burke86/jaxsedfit)'s spectral fitting engine. This is what a collaborator installs.
- **`code/`**: the original research prototype (`code/fit_opt.py` with environment-variable switches, batch scripts,
  plots), kept for reference. The running log of what was tried and why is in [`NOTES.md`](NOTES.md).

## Model

- **Line list.** Kurucz `gf2601.lines` (Fe II, observed and predicted levels), `gf2201.pos` (Ti II), `gf2401.pos`
  (Cr II), `gf2602.pos` (Fe III); vacuum 2000-6100 Å; log gf > -4, E_low < 9 eV, E_up < 14.5 eV (24,063 lines). The
  default is the pruned list of 9,819 lines carrying 99.9% of each species' flux in seven early fits. Both lists ship
  with the package (`src/feii_template/data/linelist.npz`, 0.35 MB), so no Kurucz download is needed.
- **Line strengths (learning mode).** I = A_species × P(upper term) × E(lower term) × gf / λ³ × exp(θ_multiplet), with
  θ only for Fe II. Multiplet deviations and terms are free only where they carry flux in the warm start; the others
  take the mean of the free values of their species.
- **Window rule.** Within ±5,000 km/s of Mg II, H-beta, H-gamma, H-delta and He II 4686, Ti II, Cr II and Fe III lines use
  species-mean term strengths and Fe II lines lose their multiplet deviation. Under Mg II, Fe II also uses species-mean
  terms. The emission under the strong lines is therefore predicted from the term structure fitted elsewhere.
- **Caps.** Ti II and Cr II amplitudes are smoothly bounded below 0.2 × Fe II, and their rendered flux over 2250-5850 Å
  is softly limited to 0.2 × Fe II with the factor (1 + (ratio / 0.2)⁴)^(-1/4).
- **Template mode.** Intensities = Σ_k exp(a_k) H_k for a fixed line-space basis H (for example the NMF bases shipped
  in `data/nmf_basis_K{1..4}.npz`), with one bounded width and one shift.
- **Rendering.** Lines are deposited on a 25 km/s log-wavelength grid and broadened with a Gaussian by FFT. Fe III has
  its own width and shift in learning mode.

## Installation

Python ≥ 3.12, JAX 0.12, jaxsedfit from git `main`:

```bash
python3.12 -m venv ~/venvs/feii && source ~/venvs/feii/bin/activate
git clone https://github.com/burke86/feii-template.git && cd feii-template
pip install -e ".[desi,test]"     # pulls jaxsedfit from git main, JAX 0.12.1, numpyro 0.22, sparclclient, pytest
# DSPS SSP library for the host-galaxy model (about 60 MB), in the directory you run from:
curl -L -o tempdata.h5 https://portal.nersc.gov/project/hacc/aphearin/DSPS_data/ssp_data_continuum_fsps_v3.2_lgmet_age.h5
```

The SSP file path can also be set with `--ssp` or `ssp_file` in the config. On a 16 GB laptop, run one fit process at a
time and cap XLA threads, for example
`export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"`.

## Training the Fe II basis for jaxsedfit

The learning runs that build the K-component Fe II basis (learning fits per redshift slice, masked-NMF basis, K
selection in jaxsedfit) have their own guide: **[TRAINING.md](TRAINING.md)**. In short: `tools/run_training.sh`, or
`feii-train <slice>`, `feii-basis`, `feii-kselect` one step at a time.

## Quickstart (one command per step)

| Step | Command |
|---|---|
| Stream the Wu & Shen (2026) DESI DR1 VAC and keep 0.6 < z < 0.75 | `feii-stream-vac vac_bridge.fits --zmin 0.6 --zmax 0.75` |
| Select 3 quasars per EV1 cell (R_FeII × H-beta FWHM) | `feii-select vac_bridge.fits sample.fits --per-cell 3 --log selection.txt` |
| Expansion sample (luminosity split, 4 per cell, skip the first sample) | `feii-select vac_bridge.fits sample2.fits --per-cell 4 --luminosity-split --exclude sample.fits` |
| Fetch the spectra from SPARCL (one pickle per object) | `feii-fetch sample.fits spectra/` |
| Fit one spectrum (two-pass continuum, learning mode) | `feii-fit spectra/b39627515433587585.pkl --out fits/` |
| Fit many spectra with one compiled program | `feii-fit-batch spectra/*.pkl --out fits/` |
| NMF bases from fits (spectral-space loss, cross-validated) | `feii-nmf fits/fit_*.pkl --out nmf/ --kmax 6` |
| Fit in template mode with a basis | `feii-fit spectra/b39627515433587585.pkl --mode template --basis nmf/nmf_basis_K3.npz` |
| Rebuild the line list from Kurucz | `feii-build-linelist linelist.npz` |
| Compare a fit with a prototype fit | `feii-compare fits/fit_<object>.pkl <prototype>/fitopt_line5_<object>.pkl compare.pdf` |

Every command also runs as `python -m feii_template.cli <command> ...` (commands `stream-vac`, `select`, `fetch`, `fit`,
`fit-batch`, `nmf`, `build-linelist`, `compare`). Settings live in a typed config (`feii_template.FitSettings`); pass a
YAML file with `--config`:

```yaml
mode: learn
rest_range: [2200.0, 5900.0]
feii:
  dv_kms: 25.0
  line_list: pruned
  minor_cap: 0.2
  minor_flux_cap: 0.2
lines:
  mgii_narrow_cap: 0.3
optimizer:
  stage_b_lbfgs: 2500
```

In Python:

```python
from feii_template import FitSettings, fit_spectrum
from feii_template.spectra import load_spectrum

settings = FitSettings()
spec = load_spectrum("spectra/b39627515433587585.pkl", settings)
result = fit_spectrum(spec, settings)
print(result.chi2_n)              # chi2 per pixel with the quoted errors
result.parts["fe"]                # metal model on the pixels (prototype rest-frame units)
result.parts["fe_TiII"]           # per species
result.line_flux                  # per-line intensities as rendered (input for NMF)
```

To use the component in your own jaxsedfit configuration:

```python
from feii_template.component import make_feii_component
from feii_template.lines import make_broad_line_component, line_table

feii = make_feii_component("learn")                    # or make_feii_component("template", basis=3)
blr = make_broad_line_component()
cfg.agn.fit_feii = False                               # jaxsedfit's built-in Fe II off: no double counting
cfg.agn.line_table = line_table()                      # jaxsedfit table without the rows blr replaces
cfg.agn.custom_components = (feii.to_internal(),)
cfg.agn.custom_line_components = (blr.to_internal(),)
```

## How the model maps onto jaxsedfit

- **Components.** `make_feii_component` returns a `jaxsedfit.SpectralComponentSpec` with `kind="continuum"`,
  `frame="rest"`, `flux_unit="fnu_mjy"`. Its evaluator is a module-level function, so the component can be serialized
  by reference. The broad-line component (`make_broad_line_component`) has `kind="broad_line"`. Pass both through
  `cfg.agn.custom_components` and `cfg.agn.custom_line_components` as shown above. Passing them through
  `SpectrumConfig(components=...)` fails in current jaxsedfit: the spectral component config is copied with
  `dataclasses.replace`, which re-adds the unified components and raises a duplicate-name error.
- **Units and frame.** jaxsedfit passes rest-frame wavelengths and expects the observed f_ν in mJy. The evaluator
  returns f_ν = K λ_rest² F(λ_rest) with K = 3.33564 × 10⁻¹⁰ mJy per (10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹ × Å²). F equals
  (1 + z)² f_λ,obs = (1 + z) f_λ,rest, so the redshift never enters the component; amplitudes absorb the factor 1 + z
  (package amplitude = prototype amplitude × (1 + z)). Custom components are not attenuated and not broadened by the
  instrumental resolution (neither was the prototype).
- **Vector priors.** Term and multiplet strengths are vector sample sites
  (`dist.Normal(zeros(n), sigma).to_event(1)`). jaxsedfit samples them correctly (sites such as
  `spectral_custom_feii_th_up` with shape (n,)). jaxsedfit's config serializer does not support `Independent`
  priors, which breaks `fit_batch` grouping and result saving through jaxsedfit; the package therefore runs its own
  optimizer on jaxsedfit's log density and saves its own results.
- **Built-in Fe II off.** The driver sets `AGNConfig.fit_feii = False` whenever the custom metal component is present
  and refuses to build a config with both.
- **Two-pass continuum.** Pass 1 fits host, power-law disk, Balmer continuum, emission lines and jaxsedfit's
  fixed-shape Fe II template (the jaxqsofit UV + optical template, as the prototype's BG92 + UV fit). Pass 2 switches
  the template off, adds the metal model, holds every continuum parameter of pass 1 fixed (host, AGN disk, dust,
  Balmer continuum, host capture) and fits the metal model and the emission lines, warm-started from pass 1 and from
  the reference metal fit with the Fe II amplitude scaled to the pass-1 template flux. `FitSettings(two_pass=False)`
  fits everything at once (degenerate; not recommended).
- **Optimizer.** Adam (cosine-decay learning rate) then L-BFGS on jaxsedfit's negative log density in unconstrained
  coordinates, with the prototype's staged release (stage A: everything except the term strengths; stage B: all).
  Spectral jitter is fixed at zero by default so χ² uses the quoted errors, as in the prototype.
- **Batches.** `fit_spectra` builds the models with `jaxsedfit.batched.BatchedContext` (the stacking machinery behind
  `jaxsedfit.fit_batch`): spectra are padded to a common length and the per-object data and priors are arguments of
  one compiled program, so a batch compiles once per pass and runs one object at a time in memory.
  `jaxsedfit.fit_batch` itself cannot be used because it cannot hold the continuum fixed per object and cannot
  serialize vector priors.

## Prototype switches and what is ported

| Prototype (`code/fit_opt.py`, run 5) | Package | Status |
|---|---|---|
| `DV=25`, grid `LO-250` to `HI+250` | `FeIIModelConfig.dv_kms`, `grid_min`, `grid_max` | ported |
| `PRUNE_KEEP=data/prune_keep.npz` | `FeIIModelConfig.line_list="pruned"` (shipped) | ported |
| `FAST_PARAMS`, `FAST_THR` | `fast_params`, `fast_threshold` (masks from the warm start) | ported |
| `MGWIN`, `LINEWIN`, `FE_MGWIN` | `window_lines`, `window_kms`, `fe_window_mgii` | ported |
| `MINOR_CAP`, `MINOR_FLUX_CAP` | `minor_cap`, `minor_flux_cap` | ported |
| `SP_ANCHOR` | Fe II amplitude prior centered on the warm start (`anchor_sigma`) | ported for Fe II; the prototype also anchored Ti II, Cr II and Fe III (σ = 3), which is dropped |
| `BOUNDED`, `SRC_BOUNDED` | sigmoid-bounded main and Fe III widths | ported (the main width gets a wide Normal(0, 5) prior on its logit instead of none) |
| `TEMPLATE=<npz>` | `make_feii_component("template", basis=...)` | ported |
| `MG_HBSHAPE` | `LineModelConfig.mgii_hbeta_shape` (broad-line component) | ported |
| `HGHB_PRIOR` | `LineModelConfig.hg_hb_ratio` (H-gamma total = r × H-beta total, r log-normal) | ported |
| `MGNA_CAP` | `LineModelConfig.mgii_narrow_cap` | ported; narrow Mg II has its own shift and a width bounded at 2500 km/s (`mgii_narrow_fwhm_max`) instead of sharing the [O III]-constrained narrow kinematics, which custom components cannot see |
| `BALMER_FIT` (high-order Balmer series) | `LineModelConfig.high_order_balmer` | ported |
| broad H-delta, H-gamma, He I 4472, He II 4686, H-beta, He I 5877 with shared two-component kinematics | broad-line component | ported (jaxsedfit's `Hb_br`, `Hg_br`, `Hd_br`, `MgII_br`, `MgII_na` rows are removed) |
| narrow lines | jaxsedfit's narrow-line table plus [Ne III] 3869, 3968, [O III] 4363, [Fe VII] 5721 | different model (jaxsedfit's [O III] cores + wings, narrow H-gamma and H-delta, pooled narrow kinematics) |
| continuum: power law + Balmer continuum fixed from a BG92 + UV fit (`CONT_FROM`) | two-pass driver; jaxsedfit power-law disk, GRAHSP Balmer continuum and host galaxy | different continuum model (jaxsedfit's) |
| `ZONES=2`, `ESCAPE`, `EWIDTH`, `TWIDTH`, `FIXW`, `FIXW_OPT`, `UNFIT_TIE`, `MASKLINES`, `SLOPE_PRIOR` | none | not ported (experiments, not in the current configuration) |
| `INIT_FROM`, `RESET_LINE_AMPS` | `feii_init` (shipped reference fit, a prototype pickle, or parameters) | metal warm start ported; line amplitudes start from pass 1 |

## Validation

See [`validation/README.md`](validation/README.md) for the comparison of package fits with the prototype's run-5 fits
(χ²/N, the metal component, figures).

## Tests

```bash
pytest -q
```

The tests check that a single line renders with the right flux, center and FWHM; the window rule; the tying of
fixed terms; the amplitude and rendered-flux caps; that template mode with a K = 1 basis made from a fit's own
intensities reproduces learning mode; the H-gamma / H-beta ratio and the narrow Mg II cap; parity with the prototype's
saved metal and Mg II models (skipped when the prototype data are absent); and a tiny end-to-end jaxsedfit fit of a
synthetic spectrum.

## Prototype pipeline (reference)

| Step | Script |
|---|---|
| Fe II and other line lists (streamed from Kurucz, filtered) | `code/stream_lines.py` |
| Wu & Shen (2026) DESI DR1 quasar catalog, streamed and filtered to a redshift slice | `code/stream_vac.py` |
| Sample selection: S/N, BAL, host, careful reddening cuts, EV1 grid | `code/select_bridge.py`, `code/select_bridge2.py` |
| Sample spectra | `code/fetch_bridge.py` |
| Fit one spectrum (options via environment variables) | `code/fit_opt.py` |
| Batch over the sample, one fit at a time (resumable) | `code/run_bridge_batch.sh` |
| NMF of fitted line intensities | `code/nmf_spectral.py` |
| Plots | `code/plot_full.py`, `code/plot_zoom.py` |
