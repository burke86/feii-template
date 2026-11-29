"""Illustrate literature Balmer continuum and high-order Balmer series models.

Panel 1: Grandi (1982) / Dietrich et al. (2002) partially optically thick Balmer continuum,
F = F_BE B(T_e) (1 - exp(-tau_BE (lam/lam_BE)^3)), for several tau_BE and T_e.
Panel 2: high-order Balmer lines (case-B-like ratios) summed to n = 50 (QSFit, Wang et al. 2009)
versus n = 400 (Kovacevic et al. 2014), broadened to 4000 km/s, with the Balmer continuum joined at 3646 A.
"""
import numpy as np
import matplotlib.pyplot as plt
import jaxsedfit.mplstyle

plt.style.use(jaxsedfit.mplstyle.style_path())
LBE, RH, C = 3646.0, 109677.58, 2.998e5
lam = np.linspace(2000, 4200, 8000)

def planck(l, T):
    return 1 / l**5 / (np.exp(1.4388e8 / (l * T)) - 1)

def bc(l, T=15000.0, tau=1.0):
    f = planck(l, T) * (1 - np.exp(-tau * (l / LBE) ** 3))
    return np.where(l <= LBE, f, 0.0)

def ratio(n):  # case B intensity relative to H-beta (Storey & Hummer 1995 for n<=10, n^-3 tail)
    tab = {7: 0.159, 8: 0.105, 9: 0.0731, 10: 0.0530}
    return np.array([tab.get(int(k), 0.0530 * (10.0 / k) ** 3) for k in n])

def series(l, nmax, fwhm=4000.0):
    n = np.arange(7, nmax + 1)
    lc = 1e8 / (RH * (0.25 - 1.0 / n**2))
    sd = fwhm / 2.3548 / C * lc
    return (ratio(n)[:, None] * np.exp(-0.5 * ((l[None] - lc[:, None]) / sd[:, None]) ** 2) / (np.sqrt(2 * np.pi) * sd[:, None])).sum(0)

def gconv(l, f, fwhm=4000.0):  # Gaussian broadening of the edge (constant velocity width at the edge)
    sd = fwhm / 2.3548 / C * LBE
    dl = l[1] - l[0]
    k = np.arange(-5 * sd, 5 * sd + dl, dl)
    g = np.exp(-0.5 * (k / sd) ** 2); g /= g.sum()
    return np.convolve(f, g, mode="same")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
for tau, ls in [(0.1, ":"), (0.5, "--"), (1.0, "-"), (5.0, "-.")]:
    f = bc(lam, 15000, tau)
    ax.plot(lam, f / f[np.argmin(abs(lam - 3000))], ls=ls, color="C0", label=rf"$\tau_{{\rm BE}}={tau}$, $T_e=15{{,}}000$ K")
f = bc(lam, 10000, 1.0)
ax.plot(lam, f / f[np.argmin(abs(lam - 3000))], color="C3", label=r"$\tau_{\rm BE}=1$, $T_e=10{,}000$ K")
ax.axvline(LBE, color="0.6", lw=0.8)
ax.set_xlabel(r"Rest wavelength ($\rm \AA$)")
ax.set_ylabel(r"$F_\lambda$ (normalized at 3000 $\rm \AA$)")
ax.set_title("Balmer continuum (Grandi 1982)")
ax.set_xlim(2000, 4000); ax.legend(fontsize=8)

ax = axes[1]
lam2 = np.linspace(3400, 4200, 8000)
cont = gconv(lam2, bc(lam2, 15000, 1.0))
for nmax, col in [(50, "C1"), (400, "C2")]:
    s = series(lam2, nmax)
    s_edge = s[np.argmin(abs(lam2 - 3660))]  # tie BC at the edge to the series there (Kovacevic et al. 2014)
    c = cont / cont[np.argmin(abs(lam2 - 3600))] * s_edge
    ax.plot(lam2, s, color=col, lw=1, ls="--", label=rf"high-order lines $7\leq n\leq{nmax}$")
    ax.plot(lam2, s + c, color=col, lw=1.6, label=rf"lines ($n\leq{nmax}$) + Balmer continuum")
ax.axvline(LBE, color="0.6", lw=0.8)
ax.set_xlabel(r"Rest wavelength ($\rm \AA$)")
ax.set_ylabel(r"$F_\lambda$ (relative to H$\beta$ flux)")
ax.set_title(r"High-order series, FWHM 4000 km s$^{-1}$")
ax.set_xlim(3450, 4150); ax.set_ylim(0, None); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/balmer_lit/balmer_models.pdf")
print("saved")
