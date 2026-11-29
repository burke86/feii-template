# Empirical Fe II template from DESI: working log

Goal: a flexible, physically grounded Fe II (and other metal) emission model for quasar spectra, better than
the BG92 + UV templates (jaxqsofit) and the BV08 template (jaxsedfit), able to vary with excitation and
ionization. Approach: forward-model a real atomic line list (Kurucz) with fitted strengths, rather than
CLOUDY grids (radiative transfer still cannot reproduce I Zw 1 line by line) or a pixel template.

All work lives in `~/research/feii_template` (code/, data/, figures/). Fits run one at a time
(about 1.2-1.5 GB peak, 1-3 min each) with XLA capped at 4 threads.

## Test object

- DESI DR1 quasar `09d2a2d9-8871-11ef-b603-525400f334e1` (targetid 39627962240205124), z = 0.6486.
- Chosen from 2,939 SPARCL QSO spectra at 0.6 < z < 0.75 (both the Mg II and H-beta regions in DESI's range):
  S/N 38 at 4000-5500 A, R_FeII = 1.32, H-beta FWHM about 1,900 km/s. An I Zw 1-like narrow-line Seyfert 1.
- Backup object: `05d4e31e` (S/N 40, R_FeII 0.92).

## Line lists

- Kurucz `gf2601.pos` (Fe II, observed levels), `gf2601.lines` (adds predicted levels, streamed and filtered),
  `gf2201.pos` (Ti II), `gf2401.pos` (Cr II), `gf2602.pos` (Fe III). Air to vacuum above 2000 A.
- Working Fe II list (`lines_FeII_hot.npz`): 2000-6100 A, log gf > -4, E_low < 9 eV, E_up < 14.5 eV;
  11,558 lines in 2,066 multiplets. With Ti II, Cr II and Fe III: 24,063 lines.
- Loosening log gf from -3 to -5 mattered: weak intercombination lines (multiplets 48, 55) are strong in quasars.
  Predicted-level lines add mostly UV lines.

## Line-strength models tried

| Model | Idea | Outcome |
|---|---|---|
| Boltzmann baseline | strength ∝ gf exp(-E_up/kT), per-multiplet deviation ~ N(0,1) | Optical multiplets need e^4-e^7 boosts (the "Fe II problem"); the prior blocks them |
| Term factorization | strength ∝ P(upper term) × E(lower term) × gf/λ³ (optically thin branching) | Too rigid alone (χ²/N 2.98) |
| Terms + multiplet deviations | as above plus per-multiplet N(0,1) | Workable; the main model since |
| + Ti II, Cr II, Fe III | same structure, per-species amplitude, Cr II/Ti II priors ~5% of Fe II | Big gain in UV and optical (2.47 to 2.13) |
| Sobolev escape probability | lower-term populations enter through τ = τ0 gf λ P_low, β(τ) | Did not help; more ways to make a smooth floor |

## Kinematics (line widths) tried

| Variant | Outcome |
|---|---|
| One width for all metals | Width dragged to 2,600-3,500 km/s by the UV; optical blends blurred |
| Gaussian vs Lorentzian | Lorentzian slightly worse |
| UV/optical split at 3500 A | Rejected as unphysical (and the free version still went broad) |
| Width vs lower-level energy, log FWHM = a + b E_low | Physical direction (b = -0.12/eV: low levels about 3,500, metastable about 2,500 km/s) but optical still too broad |
| Width vs optical depth proxy (gf λ e^{-E_low/kT}) | Failed: widths ran to the 5,000 km/s cap, b negative (thick lines narrower), 5000-5500 A χ²/N 4.1 |

## Key results

Optical-only fit (3950-5900 A), single stage:

| Model | χ²/N optical | χ²/N 5000-5500 A | metal FWHM |
|---|---|---|---|
| Line model (terms + multiplets + metals) | **1.38** | **1.63** | 1,430 km/s |
| BG92 optical template | 2.41 | 2.42 | about 1,180 km/s total |

The line model fits every 5000-5500 A blend; BG92 underpredicts 5150-5300 A by 2-3σ. So the line set and
strength model are adequate for the optical when the optical is fit alone.

Full range (2200-5900 A, Balmer edge masked):

| Model | χ²/N | χ²/N 5000-5500 A | Mg II flux / FWHM |
|---|---|---|---|
| BG92 + UV | 2.35 | 2.50 | 1,876 / 4,120 km/s (stable in every variant) |
| Line model, one width | 2.13-2.22 | about 2.5 | Fe II takes most of Mg II |
| Line model, optical width fixed 1,430 (3500 A split) | 1.78 | 2.55 | 1,494 / 3,520 |
| Line model, escape probability | 1.94 | 2.81 | 1,401 / 3,810 |
| Line model, width vs E_low + slope prior | 1.74 | 2.53 | 962 / 10,200 (broken) |

## Mg II and line-window degeneracy

- Single-stage line model moved most of Mg II into Fe II/Cr II (Fe II peak exactly at 2800 A).
- "Fix parameters with >50% flux under the lines at baseline" made it worse (fixed terms too strong; metals
  smeared to 10,000 km/s). "Tie fixed terms to the mean of free terms" fixed that (Mg II 2,075 / 4,100 km/s).
- Injection tests (single stage): Mg II recovered at 0.29-0.73 even on self-generated spectra; BG92 recovered
  0.90 on line-model-generated spectra. A fixed shape under Mg II is what keeps templates safe.
- Two-stage fit (metals and continuum from window-free pixels, then lines with metals frozen): no leak by
  construction, but the line model's extrapolation into windows is arbitrary (Ti II a2G-z2G at 3902/3915 A
  predicted at about 45 units in the Balmer-edge window; metal floor under Mg II about 25 units). Cross test:
  metals under Mg II 2,904 vs truth 175. BG92 two-stage: Mg II unchanged, Balmer-edge residual +0.4%.

## Physical interpretation so far

1. **Optical Fe II needs strong departures from LTE** (metastable lower levels at 2.6-3.2 eV heavily
   populated, UV resonance lines suppressed by optical depth). The term factorization captures this.
2. **Optical and UV Fe II do not share one width in this object.** Optical blends want about 1,400 km/s; the
   UV metals want broader. Lines from the same upper term (for example z6P emits UV lines and multiplet 42)
   with different widths imply more than one emitting zone: the optically thick UV branches and the thin
   optical branches escape from different gas (optical Fe II farther out, consistent with longer
   reverberation lags and widths narrower than H-beta in the literature).
3. **The recurring failure is metal-continuum degeneracy.** Any flexible metal model with a free width can
   imitate a smooth continuum (UV floor replacing the Balmer continuum and power law; broad optical width
   filling valleys). Single-spectrum fits will always exploit this. A slope prior (α_λ ≈ -1.5 ± 0.5) helped.
4. **Simple width laws do not separate the zones.** Neither lower-level energy nor an optical-depth proxy
   reproduces "narrow optical, broad UV"; the shared-term coupling across UV and optical remains the limit.
5. **Extrapolation needs few parameters per object.** With thousands of free strengths per spectrum, the
   model's predictions under strong lines are unconstrained. Learning the strengths jointly from many quasars
   (NMF-style shared patterns, few amplitudes per object) is the route to template-like stability.

## Open questions / next options

- Two-zone model: two full sets of term populations with two widths (inner broad, outer narrow), each zone
  physically consistent, instead of a wavelength split or a single width law.
- Continuum: model the Balmer edge (high-order Balmer lines tied to the Balmer continuum) so the UV continuum
  is pinned; consider stronger continuum priors.
- Joint fit of 20-100 strong-Fe II DESI quasars with shared patterns.
- Check the optical-only result on the backup object.

## Literature review: Fe II emission zones (2026-11-28, abstract-level, citations checked by a research agent)

- **Optical Fe II widths** are typically about 0.7-0.75 × broad H-beta: Hu et al. 2008 (ApJ, 4,037 SDSS QSOs; medians 2,533 vs 3,445 km/s), Barth et al. 2013 (ApJ 769, 128; about 0.75, template-dependent), Gaskell et al. 2022 (AN; about 70%). Kovačević, Popović & Dimitrijević 2010 (ApJS 189, 15): Fe II 1,430 ± 440 km/s, correlates best with an H-beta intermediate (ILR) component (r = 0.73). Marinello et al. 2016: NIR Fe II about 30% narrower than Pa-beta. Our object: 1,400/1,950 ≈ 0.72, typical.
- **UV vs optical Fe II widths** in the same objects: similar on average with large scatter and weak correlation (Kovačević-Dojčinović & Popović 2015: 2,530 vs 2,360 km/s, r = 0.39; Kovačević-Dojčinović et al. 2025: 4,810 vs 4,740; Le & Woo 2019: comparable below 3,200 km/s). UV Fe II is more redshifted (1,150 vs 350 km/s; KD&P 2015). So a broad UV Fe II is not a universal rule.
- **Reverberation**: optical Fe II lags 1.5-1.9 × H-beta (Barth 2013), 2.2 × in 3C 273 (Zhang et al. 2019); equal to H-beta in most NLS1s (Hu et al. 2015). UV Fe II + Balmer continuum lags like Ly-alpha in NGC 5548 (Maoz et al. 1993).
- **Multi-component practice** splits by kinematic system, with all lines in a system sharing width and shift: Véron-Cetty, Joly & Véron 2004 (I Zw 1: Lorentzian 1,100 km/s system + narrow 280 km/s system), Dong et al. 2010/2011 (broad + narrow Fe II, narrow about 560 km/s in 60% of type 1s), Kovačević-Dojčinović et al. 2025 (each line in ILR + VBLR Gaussians, widths shared; closest analog). Nobody splits by wavelength.
- **Physics**: Ferland et al. 2009 (ApJ 707, L82): UV Fe II strongly inward-beamed because of large optical depth, optical Fe II nearly isotropic, so optical depth changes the UV/optical ratio seen from different gas. Baldwin et al. 2004: the UV bump needs about 100 km/s microturbulence or a separate dense component. Panda 2020: optical Fe II needs high density, low ionization parameter.
- **Width vs level**: only KD 2025 (forbidden / high-level groups about 450 km/s narrower; multiplets 27/28 narrower above 4,000 km/s), attributed to stratification and self-absorption.

**Interpretation for our model.** A kinematic two-zone split with full level populations per zone is the approach the literature supports. Per-zone optical depth (escape) is physically motivated (Ferland 2009). But UV and optical Fe II widths are often similar, so the broad UV width in our full-range fits may be partly continuum / Mg II / Balmer-continuum degeneracy rather than intrinsic. Tie zone widths to the H-beta kinematic components (ILR-like and broad) rather than leaving them free.

## Width vs optical depth, and the continuum decision (2026-11-28)

- **Width vs optical-depth proxy** (FWHM = exp(a + b log10 τ), τ ∝ gf λ e^{-E_low/kT}, strong-line windows masked,
  slope prior): failed. Widths ran to the 5,000 km/s cap (UV about 5,000, optical about 4,400 km/s); b = -0.23
  (thick lines narrower, opposite of the hypothesis); 5000-5500 A χ²/N 4.1 vs BG92 2.1 in the same setup.
- **Diagnosis.** In every full-range variant the metal model replaces part of the UV power law and Balmer
  continuum with a smooth pseudo-continuum; broad widths are a symptom of that, not the cause. Suspected source:
  the dense forest of high-excitation (E_low > 5 eV, many predicted-level) UV lines (17,889 of about 24,000
  lines), which becomes a floor once broadened. UV floor grew from about 15-25 (basic list) to 25-40 (hot list)
  to about 85 (escape model).
- **Decision (user).** Fix the power law and Balmer continuum at the BG92 + UV fit's values
  (`CONT_FROM=full_bg92` in `fit_opt.py`) for the single-object experiments. BG92's continuum is physically
  sensible (α_λ about -2.1, modest Balmer continuum) because its Fe II floor is fixed by the template; this
  inherits the template floor convention used in most quasar fits. Purpose: separate "can the line model
  reproduce the blend structure" from "how is flux split between Fe II and continuum". Later: a softer prior
  around the BG92 continuum, then the joint multi-quasar fit to break the degeneracy without a convention.
- **Widths.** Not tied to H-beta (user preference); bounded free widths, to see whether the broad UV width
  disappears once the floor cannot absorb the continuum.

### Result: line model on the fixed BG92 continuum

| | χ²/N total | UV | optical | 5000-5500 A | metal FWHM | Mg II flux / FWHM |
|---|---|---|---|---|---|---|
| Line model, continuum fixed to BG92 | **1.87** | **1.67** | **2.01** | 2.87 | 1,690 km/s | 1,063 / 3,580 |
| BG92 + UV | 2.35 | 2.24 | 2.43 | 2.50 | about 1,180 total | 1,876 / 4,120 |

- Fixing the continuum removed the UV metal floor (UV metal flux now about 5-10 units, like BG92) and the width
  dropped from 2,600-5,000 to 1,690 km/s. This confirms the broad widths were a symptom of continuum soaking.
- UV structure is still fitted better than BG92.
- 5000-5500 A is still worse than the optical-only fit (2.87 vs 1.63): the model is too weak at 5200 and 5320 A and
  misses 5370 A. With the continuum and width no longer to blame, the remaining cause is the shared term structure
  coupling UV and optical line strengths (the same upper and lower terms emit in both). This is what a
  two-zone model with zone-specific escape factors (Ferland et al. 2009 optical-depth beaming) would address.
- Mg II flux is low (1,063 vs 1,876) even though metals under Mg II are small (328); to check.

### Result: two-zone line model on the fixed BG92 continuum (first attempt)

Zones share upper-term populations, multiplet deviations and species amplitudes; each zone has its own
lower-term escape factors, amplitude, width and shift (zone 2 forced broader). Started cold (zone 1 at
1,400 km/s, zone 2 at +1,500 km/s, zone-2 amplitude 0.3).

| | χ²/N total | 5000-5500 A | zone 1 FWHM | zone 2 FWHM | zone-2 flux fraction (UV / optical) |
|---|---|---|---|---|---|
| Two-zone | 1.94 | 2.60 | 1,190 km/s | 5,000 (cap) | 0.40 / 0.64 |
| One-zone (same continuum) | 1.87 | 2.87 | 1,690 | — | — |

- Slightly better at 5000-5500 A (5240 and 5430 A improved) but **worse in total** even though it contains the
  one-zone model as a special case: the optimizer did not reach the one-zone solution (local minimum from the
  cold start).
- Zone 2 ran to the 5,000 km/s cap and carries 64% of the optical metal flux: a broad smooth component that
  fills the valleys between blends (an optical pseudo-continuum), the same degeneracy in a new form.
- Physically the zone split came out opposite to the expectation (optical lines mostly in the broad zone).
- Mg II flux 781 (lower again); 700 units of metals under Mg II.
- Next: warm-start from the one-zone solution (zone 1 = one-zone fit, zone 2 small), cap zone 2 lower.

### Result: two-zone, warm start + smooth bounds + staging

Changes: zone widths via sigmoid bounds (zone 1: 300-5,000 km/s; zone 2: between zone 1 and 4,000 km/s);
warm start from the one-zone fit (zone 2 at 1% amplitude, +1,200 km/s); stage A fits only zone 2, stage B
fits everything with a gentle learning rate; final loss and gradient norm reported.

| | χ²/N total | 5000-5500 A | zone 1 | zone 2 |
|---|---|---|---|---|
| Two-zone, warm start | **1.64** | **1.83** | 1,440 km/s, +116 km/s | 4,000 (cap), +3,000 km/s, 2% amplitude (3% of UV / 6% of optical metal flux) |
| One-zone (same continuum) | 1.87 | 2.87 | 1,690 km/s | — |
| Optical-only one-zone | — | 1.63 | 1,430 km/s | — |

- 5000-5500 A is now close to the optical-only quality, and every blend there is matched.
- **The warm start was not an exact embedding.** Initial χ² was 90,039, not 12,719, because the one-zone fit's
  Fe III width had run away to about 41,500 km/s (a smooth, continuum-like Fe III component), which the
  bounded two-zone code read as 3,900 km/s. So the "optimizer problem" check is not clean, and the one-zone
  fit itself was using a runaway Fe III component.
- **Zone 2 carries only 2-6% of the metal flux**, sits at the width cap, and is shifted +3,000 km/s (2σ of its
  prior). The improvement therefore comes mostly from zone 1 settling at about 1,440 km/s (the optical-only
  width) and from the better optimization, not from a physically meaningful second zone.
- Stage B gradient norm 18 (not fully converged).
- Next for a fair test: re-optimize the one-zone model the same way (bounded Fe III width, staged, gentle).
  If it reaches about the same χ², the second zone is not needed for this object.

### Fair test: one-zone re-optimized the same way (bounded widths, Fe III restarted inside bounds, staged)

| Model (BG92 continuum fixed) | χ²/N total | 5000-5500 A | metal FWHM | Mg II flux / FWHM | metals under Mg II |
|---|---|---|---|---|---|
| One-zone, original | 1.87 | 2.87 | 1,690 | 1,063 / 3,580 | 328 |
| **One-zone, bounded + staged** | **1.70** | **1.99** | 1,570 (Fe III 1,380) | 1,189 / 3,165 | 445 |
| Two-zone, warm start | 1.64 | 1.83 | 1,440 + 4,000 (2%) | 925 / 3,064 | 608 |
| BG92 + UV | 2.35 | 2.50 | about 1,180 total | 1,876 / 4,120 | 174 |

- **Most of the improvement came from fixing the optimization and the runaway Fe III width**, not from the second
  zone: one-zone 1.87 → 1.70 (2.87 → 1.99 at 5000-5500 A).
- The second zone adds Δχ² ≈ 415 for about 200 extra parameters (formally a gain), but it sits at its width cap,
  is shifted +3,000 km/s and carries 2-6% of the flux: more likely absorbing something else (red line wings,
  residual continuum shape) than a physical second Fe II zone. Not adopted for now.
- Both stage-B fits end with gradient norms 18-37: not fully converged; longer or better-conditioned optimization
  may help both.
- Lesson: bound every width smoothly (sigmoid), including Fe III; a runaway width silently becomes continuum.

### Balmer-edge region (3550-3950 A, never fitted): extrapolation of the saved fits

| Fit | χ²/N in window | mean (data - model)/model | what goes wrong |
|---|---|---|---|
| One-zone line model (bounded + staged) | 13,115 | -0.087 | spurious 600-unit line at 3908 A (Ti II a2G-z2G 3902/3915 A), bump at 3640 A |
| Two-zone line model | 92 | -0.019 | spurious features at 3570-3600, 3710 and 3745 A |
| BG92 + UV | 4.7 | +0.004 | smooth; +3.9% at 3550-3700 A (Balmer pseudo-continuum), -1.6% at 3700-3950 A |

Figure: figures/zoom_balmer_edge.pdf.

- The line model cannot extrapolate into unfitted regions: terms whose lines fall mostly in the masked region are
  unconstrained (per-term priors N(0, 3) allow factors of e^±9), so a few lines blow up. Same failure as the
  two-stage Mg II test. Ti II a2G-z2G is the repeat offender.
- BG92's residual is the expected small blue bump: data above the model just above the Balmer edge, which a
  high-order Balmer series tied to the Balmer continuum would fill in stage 2.
- Fix needed before any stage-2 Balmer modeling: tie terms whose flux lies mostly in unfitted regions to their
  species mean (the window logic), and shrink the Ti II and Cr II term priors.

### Tying unfitted terms + tighter Ti II / Cr II priors: did not fix the extrapolation

- Ties applied: 361 Fe II multiplets, 80 upper terms, 22 lower terms whose baseline flux is mostly outside the fitted
  pixels. Ti II and Cr II term priors tightened to N(0, 1). Warm start from the bounded one-zone fit.
- Result: χ²/N 1.81 (worse than 1.70; stage-B gradient norm 196, not converged from the warm start);
  5000-5500 A 2.37; Balmer-edge window still χ²/N 13,600 with the 3908 A spike at about 620 units.
- Cause: Ti II upper term z2G (th_up = +6.1) and lower term a2G (th_lo = +4.1) are boosted by about e^10, and the
  Ti II species amplitude ran to about 0.9 × Fe II (prior wanted 0.05). z2G is not tied because 89% of its
  *baseline* flux is in the fitted range; but after the boost, its a2G-z2G lines at 3902/3915 A (large gf,
  E_low = 1.1 eV) dominate. Gaussian priors are too cheap (penalty about 26) compared with the χ² gain from
  using an obscure term to patch residuals elsewhere.
- Lesson: per-object term freedom lets the fit boost obscure terms enormously; their other lines then emit
  strongly where there is no data. Priors alone cannot stop this; it needs hard bounds on term deviations and
  species amplitudes, or term strengths learned jointly from many objects.

### Per-species components (Fe II, Ti II, Cr II, Fe III) now saved and plotted

Figures: species_full_1zone_vs_bg92.pdf, species_full_2zone_and_tied.pdf, species_zoom_5000_5500.pdf,
species_zoom_mgii.pdf, species_zoom_balmer_edge.pdf (regenerated from the saved fits, no refitting; full-range
χ² in these titles includes the never-fitted Balmer-edge pixels).

- **5000-5500 A: Ti II and Cr II carry much of the blend structure.** Ti II alone makes most of the 5190-5210 A
  feature (about 8 units) and Cr II most of 5240-5340 A (about 7 units; Cr II multiplet 43 is real there, but it
  should be minor). The excellent optical fit therefore relies partly on the minor species patching Fe II
  blend shapes, against their amplitude priors (Ti II amplitude 0.9 × Fe II in the tied fit).
- **Mg II region:** Ti II and Cr II contribute near 2840-2860 A (Cr II UV multiplet near 2836-2860 A) and about
  10 units at 2940 A (Ti II). Total metals under the Mg II peak are about 7-10 units, versus about 1 for BG92.
- **Balmer edge:** the 3640 A bump and 3908 A spike are Ti II.
- Implication: before trusting any fit quality, Ti II and Cr II need hard amplitude bounds (for example
  ≤ 0.1-0.2 × Fe II), and Fe II-only fits should be compared.

### Balmer edge fitted (two-zone, warm start, Ti II / Cr II capped at 0.2 × Fe II)

Balmer-edge pixels included; high-order Balmer series (H-epsilon to H50, broad H-beta profile, case-B ratios ×
free factor) joins the fixed Balmer continuum; narrow [O II] 3728, [Ne III] 3869/3968 added.

| | χ²/N total | 5000-5500 A | Balmer window | Ti II / Fe II | Mg II flux / FWHM |
|---|---|---|---|---|---|
| Two-zone, Balmer edge fitted | **1.60** | **1.75** | **1.69** | 0.18 (cap 0.2) | 301 / 8,125 (broken) |
| Two-zone, Balmer edge extrapolated | — | 1.83 | 53 | 0.9 | 925 / 3,064 |
| BG92 + UV (extrapolated there) | 2.35 | 2.50 | 3.7 | — | 1,876 / 4,120 |

- The Ti II spikes are gone: metal emission in the Balmer window is now a few units (Fe II 4, Ti II 4, Cr II 3),
  and the window fits as well as the rest of the spectrum. The 5000-5500 A fit held up (slightly better).
- Ti II still contributes about 4.6 of the about 7 units at 5180-5220 A and sits near its cap: the 5200 A feature
  still wants something Fe II does not provide.
- The high-order Balmer factor ran to 6.9 × case B (prior 1 ± factor e): either real (dense, optically thick
  BLR enhances high-n lines) or absorbing a mismatch; to check.
- Mg II broke (flux 301, FWHM 8,125 km/s, 735 units of metals under it).
- Peak memory 4.1 GB (the 88 extra Gaussians under autodiff); still fine one at a time.

## Population sample: bridge slice (0.6 < z < 0.75), plan (2026-11-28)

Source catalog: Wu & Shen (2026), DESI DR1 quasar VAC (arXiv:2610.31416; github QiaoyaWu/desi-dr1-quasar-vac;
data at ariel.astro.illinois.edu/qsofit/DESI_DR1/). 3.3 GB compressed and the disk is 98% full, so the catalog is
streamed and filtered (`code/stream_vac.py`), keeping only bridge-slice rows and selected columns.

Cuts: SNR_ALL_MEDIAN ≥ 15; BAL_FLAG = 0; FRAC_HOST_5100 < 0.2; Galactic E(B-V) < 0.08; intrinsic reddening:
α_ν from host-subtracted L3000 and L5100, drop objects more than 0.3 redder than the blue peak of the distribution
(about E(B-V) < 0.1 for SMC dust), cross-checked with the 2500-3000 A slope and the PyQSOFit power-law slope;
one spectrum per TARGETID (highest S/N).

EV1 grid: R_FeII = EW(Fe II 4434-4684) / EW(broad H-beta) in [0, 0.5, 1, 1.5, 2.5] × broad H-beta FWHM in
[1000, 2000, 3500, 5000, 8000] km/s; 3 highest-S/N objects per cell (40-48 objects).

Per object: BG92 + UV fit (continuum), then the line model (Balmer edge fitted, Ti II / Cr II capped, edge ties,
bounded widths) started from the reference object's term strengths with staged release; consistency of term
strengths across objects is the test. Fix first: cap narrow Mg II at about 30% of broad Mg II.

### Bridge sample selected (`data/bridge_sample.fits`, log in `data/bridge_selection_log.txt`, figure `figures/bridge_selection.pdf`)

- 53,888 spectra / 51,410 objects at 0.6 < z < 0.75 → valid measurements 29,373 → S/N ≥ 15: 2,627 → Galactic
  E(B-V) < 0.08: 2,398 → not reddened: 1,579 → 46 selected (3 per EV1 cell, one corner cell has 1).
- BAL_FLAG is -1 (not evaluated) for every object here (BALs are classified from C IV, z > 1.5); Mg II troughs
  (LoBALs) must be screened from the spectra. FRAC_HOST_5100 is -1 where no host decomposition was done.
- Reddening: α_ν(3000-5100) has a blue peak at +0.23 and a clear red tail; cut at -0.07 (peak - 0.3, about
  E(B-V) < 0.1 for SMC dust). UV-optical curvature check: α_ν(2500-3000) - α_ν(3000-5100) has median -0.55 and
  robust σ 0.26; keep within 2.5σ. The PyQSOFit power-law slope is not used: it is degenerate with the
  polynomial in their continuum model (passes only 18%).
- S/N of the selected objects: 19-80.

### Bridge batch: first object (the reference) and stop (2026-11-28)

- High-order Balmer series now rendered on the 10 km/s grid and FFT-broadened (2 FFTs instead of 88 Gaussians per
  pixel); verified identical (χ² 12,146 and Balmer-window χ²/N 1.69 for the saved two-zone fit).
- Batch configuration (one zone, Ti II / Cr II capped 0.2, Ti II / Cr II term priors N(0, 1), edge ties, narrow
  Mg II cap 0.3, warm start from the non-Balmer one-zone fit) gave a worse fit of the reference object than the
  earlier best: χ²/N 1.98 vs 1.60, 5000-5500 A 2.51 vs 1.75 (BG92 level), not converged (gradient norm 14),
  Mg II 510 / 6,270 km/s. Figures: batch_ref_vs_best.pdf, batch_ref_zoom_5000_5500.pdf.
- Batch stopped after the reference (the BG92 continuum fits are kept and reused).
- Next: rerun with the configuration of the earlier best fit (two zones, Balmer edge fitted, Ti II / Cr II cap 0.2,
  no extra term-prior tightening), warm-started from that fit for every object, plus the narrow Mg II cap.

### Mg II fix (opt-in MGWIN + MGHB_PRIOR) and the fast configuration (DV, PRUNE_KEEP, FAST_PARAMS)

Mg II fix: within ±5,000 km/s of Mg II, minor-species lines use species-mean terms and Fe II lines have no
multiplet deviation; soft prior log(FWHM_MgII / FWHM_Hβ) ~ N(0, 0.3) on second-moment widths.

| Object | χ²/N batch → Mg II fix | Mg II flux batch → fix (BG92) | metals under Mg II batch → fix (BG92) |
|---|---|---|---|
| 09d2a2d9 | 1.556 → 1.562 | 529 → 906 (1,876) | 992 → 535 (174) |
| ...753418 | 1.674 → 1.705 | 585 → 2,060 (1,953) | 1,098 → 86 (122) |
| ...135718 | 1.937 → 1.961 | 3,833 → 4,024 (5,754) | 1,325 → 1,299 (243) |
| ...587585 | 1.332 → 1.339 | 1,440 → 1,406 (1,530) | 433 → 480 (171) |

Fast configuration: one zone, 25 km/s grid, pruned list (union of lines carrying 99.9% of each species' flux in 7
fits: 9,819 of 24,063), free multiplet deviations only where they carry > 0.1% of the Fe II flux (124 of 1,271),
weak terms tied (209 of 347 upper, 137 of 191 lower free).

| Object | time | χ²/N Mg II fix → fast | 5000-5500 A | Mg II flux / FWHM fix → fast |
|---|---|---|---|---|
| 09d2a2d9 | 127 s | 1.562 → 1.628 | 1.68 → 1.78 | 906 / 3,412 → 1,235 / 8,339 |
| ...753418 | 116 s | 1.705 → 1.773 | 1.66 → 1.66 | 2,060 / 6,197 → 1,870 / 6,074 |
| ...135718 | 120 s | 1.961 → 1.944 | 1.60 → 1.64 | 4,024 / 2,855 → 2,020 / 2,823 |
| ...587585 | 121 s | 1.339 → 1.336 | 1.36 → 1.33 | 1,406 / 3,696 → 1,541 / 4,151 |

- About 2x faster (about 2 min per line fit including compilation, vs about 3.5-5 min), peak memory about 1.8 GB.
- Fit quality within about 4% (two objects slightly worse, two equal or better).
- Mg II remains fragile: small configuration changes move it by up to 2x (09d2a2d9 FWHM back to 8,300 km/s;
  ...135718 flux halved with Fe II predicted strong under Mg II). The Fe II term strengths outside Mg II are
  the batch goal; Mg II needs a dedicated, more robust treatment.

## Population sample design (agreed 2026-11-28; DESI only unless SDSS is really needed)

Principles: overlapping redshift slices (≥ about 400 A rest overlap, bridge slice as hub); EV1 and luminosity
grids within each slice; luminosity overlap between neighboring slices (separate redshift from luminosity /
Eddington trends); learn on S/N ≥ 20, validate on S/N 5-15.

| Slice | z | rest coverage (DESI 3600-9800 A) | adds | learning sample |
|---|---|---|---|---|
| A | 0.05-0.25 | about 2900-9300 A | red Fe II multiplets, H-alpha, O I 8446, Ca II triplet (luminous only: host) | 60-80 |
| B | 0.25-0.45 | about 2500-7800 A | H-beta + H-alpha, links A to the bridge | about 100 |
| Bridge | 0.6-0.75 | about 2100-6000 A | UV + optical Fe II in one spectrum (45 now, expand) | 120-150 |
| C | 0.9-1.3 | about 1600-5100 A | Fe II UV 191, Fe III UV 34, Al III, Si III], C III] | about 100 |
| D | 1.5-2.2 | about 1150-3900 A | far-UV Fe II 1300-1700 A, C IV, He II 1640 | about 100 |

- Optical slices: R_FeII (4) × H-beta FWHM (4) × luminosity (2) cells, 3-4 objects each. UV slices: Mg II / C IV
  FWHM, UV Fe II / Mg II, C IV blueshift, Si III]/C III] and Al III/Si III] (16-24 cells, about 4 each).
- Special subsets (10-20 each): narrowest-line objects, DESI repeat observations (multi-epoch), radio-loud, and an
  unselected random DESI sample per slice for generalization.
- Total about 500 learning + about 20% held out + validation subsets (600-700 spectra; about 10-14 h at 4 in
  parallel).
- SDSS only if needed: e.g. multi-epoch coverage beyond DESI repeats.
- Staging: (1) bridge: dimensionality + template-mode test, expand to 120-150; (2) slices B and C: predict their
  new ranges from the bridge template first (out-of-sample), then fit jointly; (3) slices A and D; (4) random
  DESI sample in template mode.

### First NMF exploration (24 objects so far, `code/nmf_explore.py`)

- Inputs must be model-consistent: the per-line intensities first saved used free term strengths everywhere,
  including inside the strong-line windows where the model renders species-mean strengths; there the free
  values are unconstrained and some are absurdly large. Also lines outside the fitted range (2000-2250,
  5850-6100 A) are unconstrained. Fixed: new `line_flux` output (`inten_render`, window rules applied) and
  re-evaluation of finished fits (`code/eval_lineflux.sh`, fitopt_lf4_*); vectors restricted to 2250-5850 A.
- Re-evaluation reproduces the fits to median 2.6% in χ² (max 77%: the evaluation does not reapply the
  FAST_PARAMS tying; to fix by saving the masks).
- Minor species still large in rendered flux: Ti II + Cr II median 0.64 × Fe II (max 1.09). The 0.2 cap acts on
  the species amplitude, not on the rendered flux, which term boosts can multiply. Needs a cap on rendered flux.
- Log-space PCA: first component 20%, cumulative 30% (2), 39% (3), 47% (4): no sharp low-dimensional structure
  at the individual-line level.
- NMF relative reconstruction error (line space): K = 1: 0.69 (LOO 0.69); 2: 0.61 (0.64); 3: 0.55 (0.63);
  4: 0.51 (0.61); 5: 0.48 (0.61). Line-by-line intensities are dominated by blend degeneracy (strengths trade
  between overlapping lines), so line-space error overstates the spectral error; the decisive test is
  template-mode refits in spectral space, or NMF on rendered (broadened) spectra.
- K = 3 components (figures/nmf_components_K3.pdf): component 2 is classic strong optical + UV Fe II
  (4500 and 5200 A blends, 4924/5018 A, 2400-2600 A) and dominates high-R_FeII objects; component 3 dominates
  weak-Fe II objects; component 1 is sparse. Weight fractions vs R_FeII: rank correlations 0.09, 0.60, -0.58.
  Ti II features (3760, 4980 A) are prominent in components: consistent with the minor-species flux problem.

### Test: H-beta-shaped broad Mg II (MG_HBSHAPE) + Ti II / Cr II rendered-flux cap 0.2 (8 objects)

| Object | χ²/N before → after | Mg II flux before → after (BG92) | Mg II scale × Hβ widths | Ti II in Mg II core |
|---|---|---|---|---|
| 09d2a2d9 | 1.67 → 1.72 | 1,515 → 1,827 (1,876) | 1.79 | 1.2 → 0.1 |
| ...753418 | 5.17 → 5.38 (still failed fit) | 2,409 → 2,205 (1,953) | 1.15 | 0 → 0 |
| ...135718 | 2.08 → 2.04 | 2,438 → 4,334 (5,754) | 0.93 | 25.1 → 0.1 |
| ...587585 | 1.38 → 1.37 | 1,644 → 1,506 (1,530) | 1.56 | 0.4 → 0.1 |
| ...262895 | 2.12 → 2.05 | 2,771 → 3,050 (3,272) | 0.91 | 0.2 → 0 |
| ...500995 | 1.88 → 1.99 | 761 → 985 (818) | 0.80 | 0.9 → 0 |
| ...782467 | 1.24 → 1.25 | 1,502 → 1,561 (1,590) | 0.95 | 1.2 → 0.1 |
| ...118183 | 1.60 → 1.60 | 2,085 → 2,012 (2,890) | 1.09 | 1.4 → 0.2 |

- Mg II flux now within about 0.85-1.2 × BG92 for 6 of 8 (median about 0.96); Ti II gone from under Mg II;
  rendered Ti II pinned at the 0.2 cap in 7 of 8 (Cr II 0.07-0.2). Overall χ² essentially unchanged.
- The reported Mg II FWHM (half maximum of the broad profile) is unreliable for this two-component shape: the
  narrow and very broad Hβ components give a narrow core on a broad base, so half-max jumps (e.g. 13,984 km/s
  for the reference with scale 1.79). Use the second-moment width or the scale factor instead.
- Width scale ran to 1.79 and 1.56 (prior 1 ± 0.25) in two objects: Mg II broader than Hβ there, or absorbing
  metal flux in the wings.
- ...135718 zoom (figures/mghb_zoom_mgii_135718.pdf): metals under Mg II are now Fe II at 2750 and 2850 A, the
  same places as the data-minus-BG92 excess, but about 1.5-2x stronger; residual +3σ at 2835 A.
- Ti II sitting at its cap in most objects suggests Ti II is still used to patch residuals; worth a lower cap or
  checking which Ti II features carry the flux.

### Batch run 5 (current defaults) and known caveats (2026-11-28, accepted as good enough for now)

Configuration: one zone, 25 km/s grid, pruned list, fewer free parameters, Balmer edge fitted with the high-order
series, window rule under Mg II, H-beta, H-gamma, H-delta, He II (Fe II under Mg II uses species-mean terms),
H-beta-shaped broad Mg II (width scale ~ 1 ± 0.25, offset ~ 0 ± 1000 km/s), Ti II / Cr II capped at 0.2 × Fe II in
amplitude and rendered flux, narrow Mg II ≤ 0.3 × broad, H-gamma/H-beta prior, amplitude anchor, line-flux reset;
each object warm-started from its own run-3 fit. Outputs fitopt_line5_*, summary in data/batch/summary5.txt.

First 4 objects: all beat BG92 (χ²/N 1.35-2.15 vs 1.62-3.57); the previously failed ...753418 is fixed (1.79,
Mg II 1,914 vs BG92 1,953); Mg II width scales 0.77-1.33.

Caveats to carry forward:
1. **Mg II flux is low against BG92** (about 0.65-1.0 ×; ...135718 at 0.66): the term model predicts more Fe II
   under Mg II than the BG92 template. Unresolved which is right; Mg II values are provisional.
2. **Ti II sits at the 0.2 rendered-flux cap in essentially every object** (Cr II near it in some): the fit still
   uses Ti II to patch residuals. Check which Ti II features carry the flux before trusting minor-species results.
3. **Half-maximum Mg II FWHM is not meaningful** for the two-component H-beta shape (narrow core on a broad base);
   use the width scale factor or a second-moment width.
4. **DESI resolution is not modeled** (instrumental 55-150 km/s FWHM, absorbed into fitted widths); negligible for
   Fe II and broad lines, about 5-10% inflation of narrow-line widths at the blue end.
5. **Single-object fits are not fully converged** (stage-B gradient norms 5-50) and depend on warm starts.
6. **Pruned line list** comes from 7 early fits; unusual objects may need lines that were dropped.
7. **Line-space NMF is noisy** (blend degeneracy): judge dimensionality in spectral space / template-mode refits.

## Planned (after the bridge batch): jaxsedfit PR, high-order Balmer series joined to the Balmer continuum

- Current jaxsedfit main: GRAHSP Balmer continuum (`_balmer_continuum_jax`, zero redward of 3646 A); spectral line
  table stops at broad H-delta, photometric (Mor & Netzer) table at H-gamma; no H-epsilon and up. Host nebular
  (CIGALE) grid already has narrow H8, H9, H10, H-epsilon and a nebular Balmer jump.
- Plan: AGN BLR-only series (no AGN narrow high-order lines; host nebular owns those), starting after the last
  line in each path's table (spectral n = 7; photometric n = 6 or add broad H-delta and start at 7), H-beta broad
  profile with case-B ratios × one free factor (prior about a factor 3), up to n ≈ 50 broadened with the Balmer
  continuum velocity so it joins the edge; one implementation for photometric and spectral paths (grid + FFT);
  test that AGN + host emission over 3646-4000 A is not double counted on a simulated spectrum.
- PR must include before/after plots of the fit on a real DESI spectrum with a strong small blue bump.

### Spectral-space NMF preview (41 first-sample run-5 fits, render FWHM 1500 km/s, `code/nmf_spectral.py`)

| K | in-sample relative error | 5-fold CV median |
|---|---|---|
| 1 | 0.513 | 0.479 |
| 2 | 0.427 | 0.425 |
| 3 | 0.390 | 0.415 |
| 4 | 0.364 | 0.407 |
| 5 | 0.344 | 0.397 |
| 6 | 0.326 | 0.389 |

- Biggest gain from K = 1 to 2; slow steady gains after, no clear knee. CV error stays near 0.4: much of the
  object-to-object scatter in the fitted metal spectra is not captured by a few shared components (likely
  per-object fit noise/degeneracy plus real diversity). Decisive test is still template-mode refits in data space
  (χ² vs the full fits and BG92 as K grows), on the larger sample. Bases saved as data/nmf_basis_K{1..6}.npz.

### Caveat 8 (found 2026-11-28, 11:40 PM): metal width at its upper bound in run 5

In 35 of 66 run-5 fits the metal FWHM sits at the 5,000 km/s bound (median 5,000; 16-84% 2,080-5,000 km/s).
The fits in which the window rule, Mg II shape and caps were added let the iron broaden into a smooth
pseudo-continuum again (the earlier optical-only width was about 1,400 km/s; the reference was 1,260-1,690 km/s
in earlier configurations). The packaged jaxsedfit version shows the same (3 of 4 objects). This undermines the
learned line strengths and the NMF until fixed: candidates are a prior tying the metal width to the broad H-beta
width (the literature ratio about 0.7-0.75) or a lower bound, checked against the optical-only fits.

### Slice B and C samples (selected 2026-11-29, 1:01 AM)

Scripts are `code/stream_vac_slices.py` (one streaming pass of the VAC, writes `data/vac_sliceB_z025_045.fits` with
49,770 spectra and `data/vac_sliceC_z090_130.fits` with 294,331 spectra, same columns as the bridge VAC),
`code/select_slices.py` (writes `data/slice{B,C}_sample.fits` and `data/slice{B,C}_selection_log.txt`) and
`code/fetch_slices.py` (SPARCL download, skips existing pickles, verifies each one). `fetch_bridge.py` is unchanged.
Both tables have a boolean HELD_OUT column.

- Slice B (0.25 < z < 0.45). Cuts as for the bridge. Valid H-beta, optical Fe II and LOGL3000/4200/5100, S/N ≥ 15,
  BAL_FLAG ≠ 1, host fraction at 5100 A < 0.2, Galactic E(B-V) < 0.08 leave 2,146 objects. LOGL2500 needs z > 0.44, so
  the curvature check compares the 3000-4200 A and 3000-5100 A colors (2.5 robust sigma), with the red cut at 0.3
  below the blue peak of the 3000-5100 A color. 1,031 objects pass. The EV1 grid (R_FeII × H-beta FWHM, 2 per cell)
  gives 30 training objects (cell R 1.5-2.5, FWHM 5000-8000 is empty) plus 5 held out. S/N 26-85.
- The host cut did not need relaxing, but the host cut is not doing what it seems. Every object with a host
  decomposition (FRAC_HOST_5100 ≥ 0) lacks LOGL3000, so the valid-measurement cut removes all 190 of them at S/N ≥ 15.
  All 35 selected objects have FRAC_HOST_5100 = -1 (no host decomposition). The same LOGL3000 requirement applies to
  the bridge. Host light should still be checked in the fits.
- Slice C (0.9 < z < 1.3). Valid Mg II, UV Fe II and LOGL2500/3000/4200, S/N ≥ 15, BAL_FLAG ≠ 1, E(B-V) < 0.08 leave
  8,357 objects. No host cut. Color cut on the 2500-4200 A color (red cut at 0.3 below the blue peak) with the
  2500-3000 A color difference within 2.5 robust sigma. 6,584 objects pass. Grid of R_FeII,UV = FE_UV_EW / EW(broad
  Mg II) in quartiles (edges 1.03, 1.23, 1.54) × Mg II FWHM (1000, 2500, 4000, 6000, 10000 km/s), 2 per cell, gives 32
  training objects plus 5 held out. S/N 23-100. MGII_BR has the same layout as HBETA_BR (index 3 FWHM, index 4 EW).
- BAL_FLAG is -1 (not evaluated) for every object in both slices, so the BAL cut removes nothing. Mg II BALs in
  slice C must be screened by eye or in the fits.
- Held out, slice B: 39627640323181613, 39627796909136949, 39627196259632325, 39627914097983637, 39627829947664115.
- Held out, slice C: 39633562873367267, 39627654256656874, 39633419142957282, 39627658597767397, 39627812474196296.
- Spectra: all 72 saved as `data/b<TARGETID>.pkl` (35 for B, 37 for C, none existed before), all pass the checks
  (finite flux where ivar > 0, key lines covered). Rest coverage of good pixels is about 2510-7840 A for B
  (blue end 2507-2872 A, red end 6841-7837 A) and about 1570-5150 A for C (blue end 1567-1886 A, red end 4275-5147 A).
  The pickles add the keys R_FEII_UV and FWHM_MGII. In slice C, R_FEII and FWHM_HB are NaN.
- Caveat. In the slice B table and pickles R_FEII_UV is 0, not NaN, because UV Fe II is not fitted at these
  redshifts (FE_UV_EW = 0). Read 0 as not measured. The script now writes NaN but the files were not regenerated.

### Caveat 8 revisited (2026-11-29, 12:40 AM): what drives the metal width to its bound

The entry above blamed the window rule, the Mg II shape and the caps. The saved fits do not support that. The
metal FWHM was already at the 5,000 km/s bound in 8 of 16 run-3 fits and 16 of 34 run-4 fits, and the same
objects sit at the bound in every run.

| R_FeII | objects | at bound (run 5) |
|---|---|---|
| < 0.4 | 13 | 11 |
| 0.4-0.8 | 18 | 12 |
| 0.8-1.2 | 16 | 8 |
| > 1.2 | 18 | 4 |

- Width vs R_FeII: Spearman -0.47. Width vs H-beta FWHM: +0.44. The metal share of the 4400-5500 A flux is the
  same (about 8.5%) at the bound and below it.
- Reading: in weak-iron objects the blends do not pin the width, and the metals become a smooth
  pseudo-continuum filling whatever the continuum leaves (the prototype has no host and a fixed Balmer
  continuum). The second broad H-beta component does the same (FWHM 30,000-474,000 km/s in run 5).
- Broad-H-beta objects should have broader Fe II, but at about 0.75 x FWHM(H-beta) (about 2,700 km/s here), not
  5,000.
- Test: the package gained an optional width tie (penalty in ln FWHM around 0.75 x the broad H-beta half-maximum
  FWHM, H-beta held fixed inside the penalty). The 8-object test (with and without the tie) is in
  ~/research/feii_template-pkg/validation/width_test.

### Width test result and the very broad component (2026-11-29, 2:25 AM; package on jaxsedfit PR #183)

8 objects, package defaults, with and without the 0.75 x FWHM(H-beta) width tie
(~/research/feii_template-pkg/validation/width_test, summary_notie.csv and summary_tie075.csv).

- The package (jaxsedfit host, free Balmer continuum) already moves the metal width off the bound: 2 of 8 near
  5,000 km/s against 6 of 8 in run 5. Those 2 have broad H-beta FWHM 6,600-8,000 km/s, where 0.75 x FWHM(H-beta)
  is 5,000-6,000 km/s, so the bound is physical there. Metal / H-beta width ratios are 0.3-1.0.
- The tie changed nothing measurable (chi2, widths, H-gamma and H-delta ratios, metal flux in the H-gamma and
  H-delta windows all within about 1%). It is kept on as a cheap guard.
- Package chi2/N matches or beats the prototype in 6 of 8 (largest gains 1.49 to 1.15 and 2.15 to 1.90).
- Problem found: on the reference object broad H-delta/H-beta = 3.9. The very broad H-beta-shaped component ran
  to FWHM 57,000 km/s at -7,000 km/s and its H-delta (and He II 4686) flux acts as a smooth continuum at
  3800-4500 A. Added an H-delta/H-beta prior (0.18, width 0.5 in ln) and a soft 15,000 km/s wall on the broad
  FWHMs (package commit d512b52). H-delta/H-beta fell only to 2.3 (component at 30,000 km/s, -17,000 km/s, at a
  cost of about 24 nats): the data want a smooth excess there that nothing else supplies (pass 2 holds the pass-1
  continuum fixed). Candidate: the optical Fe II quasi-continuum of weak lines below the log gf > -4 cut
  (Kovacevic-Dojcinovic et al. 2023). The metals do not take this flux (width and H-delta-window flux unchanged),
  so the basis is not affected; broad H-delta and He II 4686 fluxes are unreliable until this is modeled.

Overnight run started 2:28 AM (~/research/feii_template-pkg/tools/overnight.sh 0.75, log training/overnight_log.txt):
bridge (51 train + 15 held out), slice C, slice B, masked-NMF basis, template-mode K = 2, 3, 4 on the 25 held-out
objects, then the 90 new bridge objects.

### Slice A and D samples (selected 2026-11-29, 12:06 PM)

Same scripts as slices B and C, now driven by slice keys: `code/stream_vac_slices.py A D` (one streaming pass, writes
`data/vac_sliceA_z005_025.fits` with 24,156 spectra and `data/vac_sliceD_z150_220.fits` with 627,225 spectra; these two
tables also keep LOGL1350, LOGL1700, HALPHA_BR, MGII, CIII_BR, ALIII1857, CIV, HEII1640, SIIV_OIV, CIV_FWHM_MOD and the
line STAT columns), `code/select_slices.py A` and `code/select_slices.py D` (writes `data/slice{A,D}_sample.fits` and
`data/slice{A,D}_selection_log.txt`) and `code/fetch_slices.py` (now also importable as `fetch()`). New script
`code/bal_screen.py`. The refactored `select_slices.py` reproduces the B and C picks and held-out objects exactly
(checked without writing). Running with no arguments still means B C.

- Slice A (0.05 < z < 0.25). LOGL3000 needs z > 0.2, so the valid-measurement cut asks only for H-beta, optical Fe II,
  LOGL4200 and LOGL5100, and the color is alpha_nu(4200-5100) with no second color for a curvature check (blue peak
  -0.97, cut at -1.27). The B host situation does not repeat in the same way: 1,483 of 3,080 objects at S/N ≥ 15 have
  a host decomposition (85 with FRAC_HOST_5100 < 0.2). The undecomposed objects (-1) have redder 4200-5100 colors
  (median -1.4 against -0.6 for decomposed objects with host < 0.2), so they are kept only when LOGL5100 is above the
  slice median (43.51). 718 objects pass, 60 of them decomposed. The decomposed objects are fainter (S/N ≤ 46), so all
  36 picks are undecomposed objects with LOGL5100 43.59-44.97. Host light must still be checked in the fits. Grid as
  for B gives 31 training objects (cell R 1.5-2.5, FWHM 5000-8000 has 1 object) plus 5 held out. S/N 32-111.
- Slice D (1.5 < z < 2.2). Valid Mg II, UV Fe II and LOGL1700/2500/3000, S/N ≥ 15, BAL_FLAG ≠ 1, E(B-V) < 0.08. MGII_BR is
  valid for almost every object (14,736 of 14,803 at S/N ≥ 15), so the grid uses the Mg II FWHM, not C IV. In this slice
  the VAC BAL_FLAG is evaluated (values -1, 0, 1) and removes 985 objects. Color cut on alpha_nu(1700-3000) (blue peak
  -0.42, cut at -0.72) with the 1700-2500 A color difference within 2.5 robust sigma. 10,056 objects pass. R_FeII,UV
  quartile edges 1.15, 1.35, 1.62. 32 training objects plus 5 held out after the BAL screen. S/N 19-100.
- BAL screen (`code/bal_screen.py`, plain numpy). 20-pixel boxcar on good pixels. Continuum = cubic in log flux vs log
  wavelength through the PyQSOFit line-free windows, with iterative clipping of window pixels below 0.92 x or above
  1.3 x the fit. A line is flagged when a contiguous run at least 1,500 km/s wide sits below 0.85 x continuum within
  3,000-25,000 km/s blueward of C IV, Si IV, Al III or Mg II (a line is tested when at least half of that range has good
  pixels). On the slice C sample the screen flags exactly 2 of 37, 39627694878497247 (Al III 2,600, Mg II 7,180 km/s)
  and 39633419142957282 (held out; Al III 7,660, Mg II 9,150 km/s), the two known BALs. Slice B: 0 of 35. Slice C files
  are unchanged.
- In slice D the screen runs inside the selection. Each candidate is downloaded and screened in S/N order, and a
  flagged object is replaced by the next-best object in the same cell. 44 candidates screened, 7 rejected (C IV troughs,
  one also Si IV): 39627818488826205, 39633339736394452, 39633278923179863, 39627690461893309, 39633296950297042,
  39627676691995649, 39633565742270724. Two of these troughs are only 1,700 and 2,200 km/s wide (39627690461893309,
  39633296950297042). Their pickles stay in data/ but are not in the sample. The widest sub-threshold run among the
  picks is 1,370 km/s (C IV, 39633421907004476).
- Slice A: the Mg II trough range starts at 2,566 A rest, below the blue edge at z < 0.25 (blue end ≥ 2,936 A), so the
  screen tests no line there (0 of 36 flagged, nothing covered).
- Held out, slice A: 2305843020420877436, 39627597734219160, 39633000270398229, 2305843036438935891, 39628033950223715.
- Held out, slice D: 39633278931570093, 39627784221368972, 39633353049113314, 39627709688583146, 39628506178521419.
- Spectra: 80 new pickles (36 for A, 37 for D, 7 rejected BALs). None existed before. All 73 sample pickles pass the
  checks (finite flux where ivar > 0, H-beta and H-alpha covered for A, C IV and Mg II covered for D). Rest coverage of
  good pixels is about 2940-9280 A for A (blue end 2936-3400 A, red end 8012-9278 A) and about 1140-3930 A for D (blue
  end 1135-1440 A, red end 3098-3929 A). In slice A, R_FEII_UV and FWHM_MGII are NaN. In slice D, R_FEII and FWHM_HB are
  NaN.

### First jaxsedfit test of a K = 3 basis (2026-11-29, 12:30 PM; preliminary)

Basis: masked NMF (line space, loss on 1500 km/s renders), K = 3, 500 iterations, from 81 training fits (bridge +
slice C, chi2/N <= 3.5); exported by tools/export_basis.py at 900 km/s with the composite outside 1596-5841 A
(~/research/feii_template-pkg/training/basis_prelim). Fits: plain jaxsedfit (branch agent/feii-basis, PR #183
setup, spectrum only, MAP), composite vs inline basis (tools/basis_validate.py, figures in
validation/jaxsedfit_basis/figures).

| object | R_FeII | chi2/N composite -> basis | 2200-3500 A | 3550-3950 A | 4400-5500 A |
|---|---|---|---|---|---|
| b39628523287087476 | 0.21 | 3.46 -> 3.41 | 2.74 -> 2.95 | 7.44 -> 6.66 | 2.56 -> 2.56 |
| b39627539500500995 | 0.79 | 2.14 -> 2.53 | 2.20 -> 2.25 | 3.28 -> 3.13 | 1.84 -> 2.60 |

- The basis Fe II is spiky and gappy: it falls to zero between blends (3000-3100, 3950-4100, 4600-4800 A) where the
  composite has a smooth floor, and the residuals of the basis fit are positive at 4400-4600 and 4900-5000 A.
- How the pieces divide: the K components carry only the relative line strengths (shape). Each is rendered at a
  fixed intrinsic FWHM of 900 km/s (the composite's convention). jaxsedfit broadens the mixture separately with one
  free Gaussian shared by all components (total FWHM feii_fwhm, prior centered at 3,000 km/s, maximum 10,000 km/s;
  convolution by sqrt(FWHM^2 - 900^2)) and one shift. Free Fe II parameters: amplitude, K - 1 logits, width, shift.
- Likely cause (to confirm): the multiplicative line-space NMF drives weak lines to exactly zero, so components keep
  only strong lines. In the training fits many weak lines blended by the large metal widths (median about
  3,400 km/s) made a smooth floor; a sparse basis broadened by one Gaussian cannot recover it. Also, the loss
  compares 1500 km/s renders, so the basis is unconstrained (and can be spiky) on finer scales, which matters when
  jaxsedfit fits a width below 1500 km/s (narrow-line Seyfert 1s).
- Options:
  1. **Spectral-space basis (preferred to try first):** run the masked NMF directly on each fit's rendered metal
     spectrum (Fe II + Fe III at a common intrinsic width, e.g. 900 km/s, masked to its observed range) instead of on
     line intensities. Components are then spectra, weak-line floors are kept, and jaxsedfit uses them as they are.
     Loses the line-space form, so package template-mode fits would need a spectral basis path (or K selection is
     done in jaxsedfit instead).
  2. Keep line space but regularize: a minimum-flux floor or smoothness penalty on H, more iterations, or a render
     width in the loss matched to the intrinsic 900 km/s.
  3. Render the export at each line's training width distribution rather than one intrinsic width (does not fix the
     zeroed weak lines).

### Spectral basis and the Ti II / Cr II decision (2026-11-29, 1:05 PM)

- The spectral-space K = 3 basis (tools/build_spectral_basis.py, NMF on each fit's rendered metal spectrum) did no
  better than the line-space basis on the same 6 objects (composite best overall in 4 of 6 in both cases;
  validation/jaxsedfit_spectral). So sparsity was not the main cause of the optical shortfall.
- Both bases excluded Ti II and Cr II, which carry a median 28% (UV 2250-3500 A), 29% (3500-4400 A) and 13%
  (4400-5500 A) of the training fits' metal flux, much of it between the Fe II blends.
- Decision (user): include Ti II and Cr II; for jaxsedfit the whole metal blend (Fe II, Fe III, Ti II, Cr II) is the
  "Fe II" template. The spectral basis was rebuilt that way (training/basis_prelim/feii_desi_nmf_spectral_all_K3.npz,
  relative error 0.516) and is being tested on the same 6 objects (validation/jaxsedfit_spectral_all).
- Masked-NMF artifact: with only slice C covering 1596-2250 A, one component became a slice-C-only far-UV piece (its
  weight scale is not comparable). Slice D overlap or a smoothness tie should fix this. Bases now put every mean
  weight at 1 (components scaled to their typical amplitude) so the N(0, 1) logit prior does not pin small ones.
