"""feii_template: a Kurucz line-list Fe II (plus Ti II, Cr II, Fe III) model for quasar spectra.

The model runs as a custom component inside jaxsedfit's spectral fitting engine.
Main entry points:

- :func:`feii_template.component.make_feii_component` builds the jaxsedfit component
  (learning mode with the term model, or template mode with an NMF basis).
- :func:`feii_template.lines.make_broad_line_component` builds the broad-line
  component with the emission-line customizations jaxsedfit lacks.
- :func:`feii_template.fitting.fit_spectrum` fits one spectrum (two-pass continuum),
  and :func:`feii_template.fitting.fit_spectra` fits many with one compiled program.
"""
import jax as _jax

_jax.config.update("jax_enable_x64", True)

from .config import FeIIModelConfig, FitSettings, LineModelConfig, OptimizerConfig, load_config, save_config  # noqa: E402
from .linelist import LineList  # noqa: E402

__all__ = ["FeIIModelConfig", "FitSettings", "LineModelConfig", "OptimizerConfig", "LineList", "load_config", "save_config",
           "make_feii_component", "make_broad_line_component", "fit_spectrum", "fit_spectra"]
__version__ = "0.1.0"


def __getattr__(name):
    if name == "make_feii_component":
        from .component import make_feii_component

        return make_feii_component
    if name == "make_broad_line_component":
        from .lines import make_broad_line_component

        return make_broad_line_component
    if name in ("fit_spectrum", "fit_spectra"):
        from . import fitting

        return getattr(fitting, name)
    raise AttributeError(name)
