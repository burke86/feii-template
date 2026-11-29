# Legacy scripts

Earlier stages of the single-object experiments, kept for reference (see `NOTES.md` for what each test found).
They are superseded by `code/fit_opt.py` and are not used by the batch pipeline.

- `fit1.py`: first single-object fits (Boltzmann baseline, term factorization, multi-species), BG92 and BV08 comparisons.
- `fit2.py`: line windows around primary lines, standard jaxsedfit Mg II, parameter fixing/tying under lines.
- `fit3.py`: first high-order Balmer series implementation.
- `fit4.py`: two-stage fit (metals and continuum from window-free pixels, then lines with metals frozen).
- `make_injection.py`: synthetic spectra for the Mg II injection-recovery tests.
- `plot_fit1.py`, `plot_standard.py`, `plot_standard_pair.py`: plots for the fit1-era outputs.
- `linelist.py`: first Kurucz `gf2601.pos` parser (superseded by `code/stream_lines.py`).
