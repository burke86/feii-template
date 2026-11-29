"""Simple broad absorption line (BAL) trough screen for slice-sample DESI spectra (plain numpy, no fitting package).

The VAC BAL_FLAG is -1 everywhere, so troughs are found directly in each pickle:
1. Smooth the flux with a 20-pixel boxcar over good pixels (ivar > 0).
2. Fit a low-order continuum, log(flux) as a cubic in log(lambda), through the PyQSOFit line-free windows, with
   iterative asymmetric clipping (window pixels below 0.92 x or above 1.3 x the fit are dropped) so that troughs
   and emission inside the windows do not pull the fit.
3. In the velocity range 3000-25000 km/s blueward of C IV 1549, Si IV 1400, Al III 1857 and Mg II 2799 (each line is
   tested only when at least half of the range has good pixels), flag any contiguous run at least 1500 km/s wide
   where the smoothed flux sits below 0.85 x the continuum.
Usage: python bal_screen.py sliceC_sample.fits [more tables]   (prints one row per object; flagged objects marked BAL)
       import: from bal_screen import screen; screen(pickle_path) -> dict(line name -> widest trough width in km/s)
"""
import os, sys, pickle, numpy as np
C_KMS = 299792.458
LINES = {"CIV": 1549.06, "SiIV": 1399.8, "AlIII": 1857.4, "MgII": 2798.75}
VMIN, VMAX, MINWIDTH, DEPTH, NSMOOTH = 3000.0, 25000.0, 1500.0, 0.85, 20
WINDOWS = [(1275, 1290), (1350, 1360), (1445, 1465), (1690, 1705), (1770, 1810), (1970, 2400), (2480, 2675), (2925, 3400),
           (3775, 3832), (4000, 4050), (4200, 4230), (4435, 4640), (5100, 5535), (6005, 6035), (6110, 6250), (6800, 7000),
           (7160, 7180), (7500, 7800), (8050, 8150)]  # PyQSOFit continuum windows (rest A), 1150-1170 dropped (Ly-alpha wing)

def smooth_and_continuum(wave_rest, flux, ivar):
    g = (ivar > 0) & np.isfinite(flux)
    w, f = wave_rest[g], flux[g]
    k = np.ones(NSMOOTH) / NSMOOTH
    fs = np.convolve(f, k, mode="same") / np.convolve(np.ones_like(f), k, mode="same")  # edge-corrected boxcar
    inwin = np.zeros(len(w), bool)
    for a, b in WINDOWS: inwin |= (w > a) & (w < b)
    use = inwin & (fs > 0)
    x = np.log10(w / 3000.0); deg = 3
    for _ in range(8):
        if use.sum() < 50: return w, fs, None
        c = np.polyfit(x[use], np.log10(fs[use]), deg if use.sum() > 500 else 1)
        cont = 10 ** np.polyval(c, x)
        new = inwin & (fs > 0.92 * cont) & (fs < 1.3 * cont)
        if np.array_equal(new, use): break
        use = new
    return w, fs, cont

def screen(path):
    d = pickle.load(open(path, "rb"))
    w, fs, cont = smooth_and_continuum(d["wave"] / (1 + d["z"]), d["flux"], d["ivar"])
    out = {}
    if cont is None: return out
    for name, L in LINES.items():
        lo, hi = L * (1 - VMAX / C_KMS), L * (1 - VMIN / C_KMS)
        m = (w > lo) & (w < hi)
        if m.sum() < 2 or (w[m].max() - w[m].min()) < 0.5 * (hi - lo): continue
        v = C_KMS * (L - w[m]) / L  # outflow velocity (km/s), positive blueward
        below = fs[m] / cont[m] < DEPTH
        best, start = 0.0, None
        for i in range(len(below) + 1):
            if i < len(below) and below[i]:
                if start is None: start = i
            elif start is not None:
                best = max(best, v[start] - v[i - 1]); start = None
        out[name] = best
    return out

def flagged(res):
    return [k for k, wid in res.items() if wid >= MINWIDTH]

if __name__ == "__main__":
    from astropy.table import Table
    D = "/Users/colinburke/research/feii_template/data"
    for tab in sys.argv[1:]:
        s = Table.read(f"{D}/{tab}"); nflag = 0
        print(f"{tab}: widest run below {DEPTH} x continuum (km/s) per line; '-' = line range not covered")
        for row in s:
            p = f"{D}/b{int(row['TARGETID'])}.pkl"
            if not os.path.exists(p): print(f"  {int(row['TARGETID'])}  missing pickle"); continue
            r = screen(p); fl = flagged(r); nflag += bool(fl)
            print(f"  {int(row['TARGETID']):>20d}  z={row['Z_SYS']:.3f}  " + "  ".join(f"{k}={r[k]:5.0f}" if k in r else f"{k}=    -" for k in LINES)
                  + ("  BAL (" + ", ".join(fl) + ")" if fl else ""))
        print(f"{nflag} of {len(s)} flagged")
