"""Figures: package fit against the prototype's saved fit.

All figures use jaxsedfit's matplotlib style, are written as PDF, and have no
suptitle. Flux densities are in the prototype's rest-frame units
(1e-17 erg s^-1 cm^-2 Å^-1).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FLUX_LABEL = r"$f_\lambda$ ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)"
WAVE_LABEL = "Rest-frame wavelength (Å)"
SPECIES_COLORS = {"FeII": "#38a169", "TiII": "#805ad5", "CrII": "#b7791f", "FeIII": "#d53f8c"}


def use_style() -> None:
    """Apply jaxsedfit's matplotlib style."""
    try:
        from jaxsedfit import style_path

        plt.style.use(style_path())
    except Exception:  # pragma: no cover - jaxsedfit missing or older
        pass


def _res(d):
    return d if isinstance(d, dict) else d.to_dict()


def compare_figure(result, prototype_pkl: str | Path, out_pdf: str | Path) -> dict:
    """Plot the package fit and the prototype fit of the same spectrum; return summary numbers.

    Panels: (1) data with both total models, (2) normalized residuals of both,
    (3) the metal component of both with the package's per-species parts, then zooms
    on Mg II and on 4400-5500 Å.
    """
    use_style()
    R = _res(result)
    L = pickle.load(open(prototype_pkl, "rb"))
    w, y, e = R["wave_rest"], R["flux"], R["err"]
    parts = R["parts"]
    fig, axes = plt.subplots(5, 1, figsize=(12, 15), gridspec_kw=dict(height_ratios=[3, 1.2, 2, 2, 2]))
    ax = axes[0]
    ax.plot(w, y, color="0.6", lw=0.6, label="DESI spectrum")
    ax.plot(L["w"], L["model"], color="#3182ce", lw=0.9, label=f"prototype ($\\chi^2/N$ = {L['chi2'] / L['n']:.3f})")
    ax.plot(w, parts["total"], color="#e53e3e", lw=0.9, label=f"package ($\\chi^2/N$ = {R['chi2'] / R['n']:.3f})")
    ax.plot(w, parts["continuum"], color="#e53e3e", lw=0.7, ls="--", label="package continuum (pass 1, fixed)")
    ax.plot(L["w"], L["pl"] + L["bc"], color="#3182ce", lw=0.7, ls="--", label="prototype continuum (BG92 fit, fixed)")
    ax.set_ylabel(FLUX_LABEL)
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1]
    ax.plot(L["w"], (L["y"] - L["model"]) / L["sig"], color="#3182ce", lw=0.5, label="prototype")
    ax.plot(w, (y - parts["total"]) / e, color="#e53e3e", lw=0.5, alpha=0.8, label="package")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylim(-8, 8)
    ax.set_ylabel("Residual (σ)")
    ax.legend(fontsize=8, ncol=2)
    for k, (ax, lo, hi) in enumerate(((axes[2], w.min(), w.max()), (axes[3], 2600.0, 3100.0), (axes[4], 4300.0, 5500.0))):
        ax.plot(L["w"], L["fe"], color="#3182ce", lw=1.0, label="prototype metals")
        ax.plot(w, parts["fe"], color="#e53e3e", lw=1.0, label="package metals")
        for s, c in SPECIES_COLORS.items():
            if f"fe_{s}" in parts:
                ax.plot(w, parts[f"fe_{s}"], color=c, lw=0.6, alpha=0.9, label=f"package {s}" if k == 0 else None)
        sel = (w > lo) & (w < hi)
        top = max(np.max(parts["fe"][sel]) if sel.any() else 1.0, np.max(L["fe"][(L["w"] > lo) & (L["w"] < hi)]) if np.any((L["w"] > lo) & (L["w"] < hi)) else 1.0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.15 * top)
        ax.set_ylabel(FLUX_LABEL)
        if k == 0:
            ax.legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel(WAVE_LABEL)
    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)
    return summary_numbers(R, L)


def _flux(w, f, lo, hi):
    k = (w > lo) & (w < hi)
    return float(np.trapezoid(f[k], w[k])) if k.sum() > 2 else float("nan")


def summary_numbers(R: dict, L: dict) -> dict:
    """χ²/N overall and in 5000-5500 Å, and metal fluxes, for the package and the prototype."""
    w, y, e, parts = R["wave_rest"], R["flux"], R["err"], R["parts"]
    r = (y - parts["total"]) / e
    k = (w > 5000) & (w < 5500)
    kl = (L["w"] > 5000) & (L["w"] < 5500)
    out = {
        "object": R["object_id"], "chi2n_proto": L["chi2"] / L["n"], "chi2n_pkg": R["chi2"] / R["n"],
        "n_proto": L["n"], "n_pkg": R["n"],
        "chi2n_5000_5500_proto": float(np.mean(((L["y"] - L["model"]) / L["sig"])[kl] ** 2)),
        "chi2n_5000_5500_pkg": float(np.mean(r[k] ** 2)),
    }
    for lab, (lo, hi) in {"uv": (2250.0, 3500.0), "opt": (4400.0, 5500.0)}.items():
        out[f"fe_{lab}_proto"] = _flux(L["w"], L["fe"], lo, hi)
        out[f"fe_{lab}_pkg"] = _flux(w, parts["fe"], lo, hi)
    if "fe_TiII" in parts and "fe_FeII" in parts:
        out["ti_over_fe_pkg"] = _flux(w, parts["fe_TiII"], 2250, 5850) / max(_flux(w, parts["fe_FeII"], 2250, 5850), 1e-30)
        out["ti_over_fe_proto"] = _flux(L["w"], L["fe_TiII"], 2250, 5850) / max(_flux(L["w"], L["fe_FeII"], 2250, 5850), 1e-30)
    if R.get("pass1") is not None:
        p1 = R["pass1"]
        out["chi2n_pass1"] = p1["chi2"] / p1["n"]
        m = ~((w > 3550) & (w < 3950))
        r1 = (y - p1["parts"]["total"]) / e
        out["chi2n_pass1_no_edge"] = float(np.mean(r1[m] ** 2))
    return out


def plot_components(result, out_pdf: str | Path) -> None:
    """Full decomposition of a package fit (data, total, continuum, lines, metals by species)."""
    use_style()
    R = _res(result)
    w, y, parts = R["wave_rest"], R["flux"], R["parts"]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
    ax[0].plot(w, y, color="0.6", lw=0.6, label="DESI spectrum")
    ax[0].plot(w, parts["total"], color="k", lw=0.8, label="model")
    ax[0].plot(w, parts["host"], lw=0.8, label="host")
    ax[0].plot(w, parts["power_law"], lw=0.8, label="power law")
    ax[0].plot(w, parts["balmer"], lw=0.8, label="Balmer continuum")
    ax[0].plot(w, parts["line_broad"] + parts["line_narrow"], lw=0.8, label="emission lines")
    ax[0].plot(w, parts["fe"], lw=0.8, label="metals")
    ax[0].set_ylabel(FLUX_LABEL)
    ax[0].legend(fontsize=8, ncol=4)
    for s, c in SPECIES_COLORS.items():
        if f"fe_{s}" in parts:
            ax[1].plot(w, parts[f"fe_{s}"], color=c, lw=0.8, label=s)
    ax[1].set_ylabel(FLUX_LABEL)
    ax[1].set_xlabel(WAVE_LABEL)
    ax[1].legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_basis_comparison(composite_npz, basis_npz, out_pdf, *, title: str = "", basis_label: str = "basis",
                          chi2: tuple[float, float] | None = None) -> None:
    """jaxsedfit fit with the composite Fe II template against a fit with a basis (training.fit_jaxsedfit output).

    Panels: (1) data and both total models with the power law + host; (2) Fe II of both fits
    with the basis fit's Balmer continuum and emission lines; (3) standardized residuals of
    both (25-pixel running mean). Flux densities are observed f_lambda (1e-17 cgs) against
    rest wavelength.
    """
    from jaxsedfit.plotting import PLOT_COLORS

    use_style()
    c, b = np.load(composite_npz), np.load(basis_npz)
    w, m, z = c["wave_rest"], c["mask"], float(c["z"])
    to_flam = lambda f: np.asarray(f) / (1.0e-17 * (w * (1 + z)) ** 2 / 2.99792458e18 / 1.0e-26)
    smooth = lambda x: np.convolve(x, np.ones(25) / 25, mode="same")
    chi = chi2 or (np.nan, np.nan)
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw=dict(height_ratios=[3, 2.2, 1.2]))
    ax[0].plot(w[m], to_flam(c["flux_mjy"])[m], color=PLOT_COLORS["data"], lw=0.4, label="data")
    ax[0].plot(w, to_flam(c["model"]), color=PLOT_COLORS["host"], lw=1.0, label=f"composite Fe II ($\\chi^2/N$ = {chi[0]:.2f})")
    ax[0].plot(w, to_flam(b["model"]), color=PLOT_COLORS["model"], lw=1.0, label=f"{basis_label} ($\\chi^2/N$ = {chi[1]:.2f})")
    ax[0].plot(w, to_flam(b["disk"] + b["host"]), color=PLOT_COLORS["agn_disk"], lw=1.0, ls="--", label="power law + host")
    ax[0].set_ylim(0, np.nanpercentile(to_flam(c["flux_mjy"])[m], 99.7) * 1.1)
    ax[0].set_ylabel(r"$f_\lambda$ ($10^{-17}$ cgs)")
    if title:
        ax[0].set_title(title, fontsize=11)
    ax[0].legend(fontsize=8, ncol=2, loc="upper right")
    ax[1].plot(w, to_flam(c["feii"]), color=PLOT_COLORS["host"], lw=1.0, ls="--", label="Fe II, composite fit")
    ax[1].plot(w, to_flam(b["feii"]), color=PLOT_COLORS["feii"], lw=1.1, label=f"Fe II, {basis_label} fit")
    ax[1].plot(w, to_flam(b["balmer"]), color=PLOT_COLORS["balmer"], lw=1.0, label="Balmer continuum + series")
    ax[1].plot(w, to_flam(b["lines"]), color=PLOT_COLORS["agn_lines"], lw=0.8, alpha=0.6, label="emission lines")
    top = max(np.nanmax(to_flam(c["feii"])), np.nanmax(to_flam(b["feii"])), np.nanmax(to_flam(b["balmer"])))
    ax[1].set_ylim(0, 1.6 * top)
    ax[1].set_ylabel(r"$f_\lambda$ ($10^{-17}$ cgs)")
    ax[1].legend(fontsize=8, ncol=2, loc="upper right")
    for fit, col, lab in ((c, PLOT_COLORS["host"], "composite"), (b, PLOT_COLORS["model"], basis_label)):
        r = (fit["flux_mjy"] - fit["model"]) / fit["err_mjy"]
        ax[2].plot(w[m], smooth(r[m]), color=col, lw=0.9, label=lab)
    ax[2].axhline(0, color="0.5", lw=0.6)
    ax[2].set_ylim(-4, 4)
    ax[2].set_ylabel("(data − model) / σ\n(25-px mean)")
    ax[2].set_xlabel(WAVE_LABEL)
    ax[2].legend(fontsize=8, ncol=2, loc="upper right")
    for a in ax:
        a.axvline(3647.05, color="0.7", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(out_pdf)
    plt.close(fig)
