"""Select redshift-slice quasar samples. Slices A (0.05 < z < 0.25) and B (0.25 < z < 0.45) use the optical EV1 grid,
slices C (0.9 < z < 1.3) and D (1.5 < z < 2.2) the UV Fe II / Mg II grid.

Cuts follow select_bridge.py where the columns exist. Each grid takes the 2 highest-S/N objects per cell (up to 32), and
5 more objects spread over the grid are marked HELD_OUT. Writes data/slice{K}_sample.fits and data/slice{K}_selection_log.txt.
Slice D candidates are downloaded (fetch_slices.fetch) and screened for BAL troughs (bal_screen.py) as they are picked;
a flagged object is skipped and the next-best object in the same cell is taken.
Usage: python select_slices.py [slice keys]   (default B C; e.g. "A D")
"""
import os, sys, numpy as np
from astropy.table import Table
D = "/Users/colinburke/research/feii_template"
NPER, NHELD = 2, 5

def load(path, lab):
    t = Table.read(path); n0 = len(t)
    o = np.lexsort((-t["SNR_ALL_MEDIAN"], t["TARGETID"])); t = t[o]; _, first = np.unique(t["TARGETID"], return_index=True); t = t[first]
    return t, [f"{n0} spectra, {len(t)} unique objects at {lab}"]

def color(la, lb, wa, wb):  # alpha_nu from two log(lambda L_lambda) values
    return -1 - (lb - la) / np.log10(wb / wa)

def slope_cut(a_main, a_short, lab_main, lab_short, log):
    """Bridge logic: red cut 0.3 below the blue peak of the main color, and keep the short-minus-main color difference within 2.5 robust sigma."""
    h, e = np.histogram(a_main, bins=np.arange(-2.0, 1.01, 0.05)); peak = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1]); red_lim = peak - 0.3
    d = a_short - a_main; dm = np.median(d); ds = 1.4826 * np.median(np.abs(d - dm))
    log.append(f"  alpha_nu({lab_main}): blue peak {peak:.2f}, median {np.median(a_main):.2f}; cut at {red_lim:.2f}")
    log.append(f"  color difference alpha_nu({lab_short}) - alpha_nu({lab_main}): median {dm:+.2f}, robust sigma {ds:.2f}; keep within 2.5 sigma")
    return (a_main > red_lim) & (np.abs(d - dm) < 2.5 * ds)

def grid_pick(t, x, y, XB, YB, xlab, ylab, xfmt, log, ok=None):
    """x indexes rows, y columns. Returns indices of picks and held-out objects.

    ok(index) -> bool, if given, is asked in S/N order and rejected objects are skipped (the next-best object in the same
    cell is taken instead). Slice D uses it for the BAL screen. Without ok the picks are those of the B and C runs."""
    good = ok or (lambda k: True)
    snr = np.asarray(t["SNR_ALL_MEDIAN"]); pick, left = [], {}
    log.append(f"  grid (rows {xlab}, columns {ylab} {YB}): available / selected")
    for i in range(len(XB) - 1):
        row = []
        for j in range(len(YB) - 1):
            m = np.where((x >= XB[i]) & (x < XB[i + 1]) & (y >= YB[j]) & (y < YB[j + 1]))[0]
            m = m[np.argsort(-snr[m])]; sel, k = [], 0
            while len(sel) < NPER and k < len(m):
                if good(m[k]): sel.append(m[k])
                k += 1
            pick += sel; row.append(f"{len(m):5d}/{len(sel)}")
            if k < len(m): left[(i, j)] = m[k:]
        log.append(f"    {xlab} {xfmt.format(XB[i])}-{xfmt.format(XB[i + 1])}: " + "  ".join(row))
    # held out: greedily choose cells far (in grid index) from cells already chosen, prefer cells with more spare objects
    held, cells, used = [], [], set()
    score = lambda c: (min([abs(c[0] - q[0]) + abs(c[1] - q[1]) for q in cells] or [99]), len(left[c]))
    for _ in range(NHELD):
        q = None
        while q is None:
            cand = [c for c in left if c not in cells] or [c for c in left if len(left[c]) > cells.count(c)]  # reuse a cell only if all are used
            if not cand: break
            c = max(cand, key=score)
            q = next((k for k in left[c] if k not in used and good(k)), None)
            if q is None: del left[c]  # every spare object in this cell is rejected
        if q is None: break
        held.append(q); used.add(q); cells.append(c)
    log.append("  held-out cells (row, column): " + ", ".join(f"({c[0]},{c[1]})" for c in cells))
    return np.array(pick, dtype=int), np.array(held, dtype=int)

def finish(t, pick, held, k, log):
    t["HELD_OUT"] = False; s = t[np.concatenate([pick, held])]; s["HELD_OUT"][len(pick):] = True
    log.append(f"selected {len(pick)} training + {len(held)} held-out objects; S/N {np.min(s['SNR_ALL_MEDIAN']):.0f}-{np.max(s['SNR_ALL_MEDIAN']):.0f}")
    cols = ["TARGETID", "SURVEY", "Z_SYS", "SNR_ALL_MEDIAN", "R_FEII", "FWHM_HB", "R_FEII_UV", "FWHM_MGII", "HELD_OUT"]
    log.append("  " + "  ".join(cols))
    for r in s: log.append("  " + "  ".join(f"{r[c]:.3f}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols))
    s.write(f"{D}/data/slice{k}_sample.fits"); open(f"{D}/data/slice{k}_selection_log.txt", "w").write("\n".join(log) + "\n")
    print("\n".join(log) + "\n")

def uv_cols(t):
    mg = np.asarray(t["MGII_BR"]); ok = (mg[:, 4] > 0) & (mg[:, 3] > 0) & (np.asarray(t["FE_UV_EW"])[:, 0] >= 0)
    t["R_FEII_UV"] = np.where(ok, np.asarray(t["FE_UV_EW"])[:, 0] / np.where(ok, mg[:, 4], 1), np.nan); t["FWHM_MGII"] = np.where(ok, mg[:, 3], np.nan)

def select_B(host_lim):
    t, log = load(f"{D}/data/vac_sliceB_z025_045.fits", "0.25 < z < 0.45 (slice B)")
    def cut(mask, why):
        nonlocal t
        log.append(f"  {why}: {mask.sum()} of {len(t)} kept"); t = t[mask]
    hb = np.asarray(t["HBETA_BR"])
    cut((hb[:, 4] > 0) & (hb[:, 3] > 0) & (np.asarray(t["FE_OPT_EW"])[:, 0] >= 0) & (t["LOGL3000"] > 0) & (t["LOGL4200"] > 0) & (t["LOGL5100"] > 0),
        "valid H-beta, Fe II and continuum (3000, 4200, 5100 A) measurements")
    cut(t["SNR_ALL_MEDIAN"] >= 15, "median S/N per pixel >= 15")
    cut(t["BAL_FLAG"] != 1, "not flagged BAL")
    cut(t["FRAC_HOST_5100"] < host_lim, f"host fraction at 5100 A < {host_lim} (or -1: no host decomposition)")
    cut(t["EBV"] < 0.08, "Galactic E(B-V) < 0.08")
    # LOGL2500 needs z > 0.44, so the UV-optical curvature uses 3000-4200 A against 3000-5100 A instead
    a_opt = color(t["LOGL3000"], t["LOGL5100"], 3000, 5100); a_short = color(t["LOGL3000"], t["LOGL4200"], 3000, 4200)
    ok = slope_cut(np.asarray(a_opt), np.asarray(a_short), "3000-5100", "3000-4200", log)
    t["ALPHA_NU"] = a_opt; cut(ok, "not reddened (optical color above the cut and normal 3000-4200 vs 3000-5100 curvature)")
    rfe = np.asarray(t["FE_OPT_EW"])[:, 0] / np.asarray(t["HBETA_BR"])[:, 4]; fw = np.asarray(t["HBETA_BR"])[:, 3]
    t["R_FEII"] = rfe; t["FWHM_HB"] = fw; uv_cols(t)
    # UV Fe II is not fitted at z < 0.45 (FE_UV_EW = 0). The first run wrote R_FEII_UV = 0 for these; NaN is the intended value.
    t["R_FEII_UV"][np.asarray(t["FE_UV_EW"])[:, 0] <= 0] = np.nan
    pick, held = grid_pick(t, rfe, fw, [0, 0.5, 1.0, 1.5, 2.5], [1000, 2000, 3500, 5000, 8000], "R_FeII", "FWHM H-beta (km/s)", "{:.1f}", log)
    return t, pick, held, log

def select_C():
    t, log = load(f"{D}/data/vac_sliceC_z090_130.fits", "0.9 < z < 1.3 (slice C)")
    def cut(mask, why):
        nonlocal t
        log.append(f"  {why}: {mask.sum()} of {len(t)} kept"); t = t[mask]
    mg = np.asarray(t["MGII_BR"])
    cut((mg[:, 4] > 0) & (mg[:, 3] > 0) & (np.asarray(t["FE_UV_EW"])[:, 0] >= 0) & (t["LOGL2500"] > 0) & (t["LOGL3000"] > 0) & (t["LOGL4200"] > 0),
        "valid Mg II, UV Fe II and continuum (2500, 3000, 4200 A) measurements")
    cut(t["SNR_ALL_MEDIAN"] >= 15, "median S/N per pixel >= 15")
    cut(t["BAL_FLAG"] != 1, "not flagged BAL")
    cut(t["EBV"] < 0.08, "Galactic E(B-V) < 0.08")
    a_main = color(t["LOGL2500"], t["LOGL4200"], 2500, 4200); a_uv = color(t["LOGL2500"], t["LOGL3000"], 2500, 3000)
    ok = slope_cut(np.asarray(a_main), np.asarray(a_uv), "2500-4200", "2500-3000", log)
    t["ALPHA_NU"] = a_main; cut(ok, "not reddened (2500-4200 color above the cut and normal 2500-3000 vs 2500-4200 curvature)")
    uv_cols(t); t["R_FEII"] = np.nan; t["FWHM_HB"] = np.nan
    r = np.asarray(t["R_FEII_UV"]); q = np.quantile(r, [0.25, 0.5, 0.75]); RB = [0.0, *q, np.inf]
    log.append(f"  R_FeII,UV = FE_UV_EW / EW(Mg II broad) quartile edges {q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f}")
    pick, held = grid_pick(t, r, np.asarray(t["FWHM_MGII"]), RB, [1000, 2500, 4000, 6000, 10000], "R_FeII,UV", "FWHM Mg II (km/s)", "{:.2f}", log)
    return t, pick, held, log

def select_A():
    """Slice A: the slice B cuts, adapted. LOGL3000 needs z > 0.2, so the color is alpha_nu(4200-5100) with no curvature check.
    The host is strong at this z: objects without a host decomposition (FRAC_HOST_5100 = -1) are kept only when LOGL5100 is
    above the median of the slice (after the S/N cut), so that the AGN dominates."""
    t, log = load(f"{D}/data/vac_sliceA_z005_025.fits", "0.05 < z < 0.25 (slice A)")
    def cut(mask, why):
        nonlocal t
        log.append(f"  {why}: {mask.sum()} of {len(t)} kept"); t = t[mask]
    hb = np.asarray(t["HBETA_BR"])
    cut((hb[:, 4] > 0) & (hb[:, 3] > 0) & (np.asarray(t["FE_OPT_EW"])[:, 0] >= 0) & (t["LOGL4200"] > 0) & (t["LOGL5100"] > 0),
        "valid H-beta, Fe II and continuum (4200, 5100 A) measurements (LOGL3000 needs z > 0.2: not required)")
    cut(t["SNR_ALL_MEDIAN"] >= 15, "median S/N per pixel >= 15")
    cut(t["BAL_FLAG"] != 1, "not flagged BAL")
    fh = np.asarray(t["FRAC_HOST_5100"]); lmed = np.median(t["LOGL5100"])
    log.append(f"  host decomposition: {np.sum(fh >= 0)} decomposed ({np.sum((fh >= 0) & (fh < 0.2))} with FRAC_HOST_5100 < 0.2), {np.sum(fh == -1)} not decomposed (-1)")
    cut(((fh >= 0) & (fh < 0.2)) | ((fh == -1) & (np.asarray(t["LOGL5100"]) > lmed)),
        f"host fraction at 5100 A < 0.2, or no host decomposition (-1) and LOGL5100 > slice median {lmed:.2f}")
    cut(t["EBV"] < 0.08, "Galactic E(B-V) < 0.08")
    a = np.asarray(color(t["LOGL4200"], t["LOGL5100"], 4200, 5100))
    h, e = np.histogram(a, bins=np.arange(-2.0, 1.01, 0.05)); peak = 0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1]); red_lim = peak - 0.3
    log.append(f"  alpha_nu(4200-5100): blue peak {peak:.2f}, median {np.median(a):.2f}; cut at {red_lim:.2f} (no second color for a curvature check)")
    t["ALPHA_NU"] = a; cut(a > red_lim, "not reddened (4200-5100 color above the cut; also removes host-reddened spectra)")
    rfe = np.asarray(t["FE_OPT_EW"])[:, 0] / np.asarray(t["HBETA_BR"])[:, 4]; fw = np.asarray(t["HBETA_BR"])[:, 3]
    t["R_FEII"] = rfe; t["FWHM_HB"] = fw; t["R_FEII_UV"] = np.nan; t["FWHM_MGII"] = np.nan  # Mg II and UV Fe II not covered
    pick, held = grid_pick(t, rfe, fw, [0, 0.5, 1.0, 1.5, 2.5], [1000, 2000, 3500, 5000, 8000], "R_FeII", "FWHM H-beta (km/s)", "{:.1f}", log)
    s = np.concatenate([pick, held]); fh_sel = np.asarray(t["FRAC_HOST_5100"])[s]
    log.append(f"  selected objects: {np.sum(fh_sel >= 0)} host-decomposed (FRAC_HOST_5100 {np.min(fh_sel[fh_sel >= 0], initial=np.nan):.2f}-{np.max(fh_sel[fh_sel >= 0], initial=np.nan):.2f}), "
               f"{np.sum(fh_sel == -1)} not decomposed; LOGL5100 {np.min(t['LOGL5100'][s]):.2f}-{np.max(t['LOGL5100'][s]):.2f}")
    return t, pick, held, log

def select_D():
    """Slice D: the slice C cuts with the continuum colors moved blueward (LOGL4200 is not covered), plus the BAL screen."""
    from fetch_slices import fetch, path
    from bal_screen import screen, flagged
    from sparcl.client import SparclClient
    t, log = load(f"{D}/data/vac_sliceD_z150_220.fits", "1.5 < z < 2.2 (slice D)")
    def cut(mask, why):
        nonlocal t
        log.append(f"  {why}: {mask.sum()} of {len(t)} kept"); t = t[mask]
    mg = np.asarray(t["MGII_BR"])
    cut((mg[:, 4] > 0) & (mg[:, 3] > 0) & (np.asarray(t["FE_UV_EW"])[:, 0] >= 0) & (t["LOGL1700"] > 0) & (t["LOGL2500"] > 0) & (t["LOGL3000"] > 0),
        "valid Mg II, UV Fe II and continuum (1700, 2500, 3000 A) measurements")
    cut(t["SNR_ALL_MEDIAN"] >= 15, "median S/N per pixel >= 15")
    cut(t["BAL_FLAG"] != 1, "not flagged BAL in the VAC (BAL_FLAG is evaluated at this z: values -1, 0, 1)")
    cut(t["EBV"] < 0.08, "Galactic E(B-V) < 0.08")
    a_main = color(t["LOGL1700"], t["LOGL3000"], 1700, 3000); a_uv = color(t["LOGL1700"], t["LOGL2500"], 1700, 2500)
    ok = slope_cut(np.asarray(a_main), np.asarray(a_uv), "1700-3000", "1700-2500", log)
    t["ALPHA_NU"] = a_main; cut(ok, "not reddened (1700-3000 color above the cut and normal 1700-2500 vs 1700-3000 curvature)")
    uv_cols(t); t["R_FEII"] = np.nan; t["FWHM_HB"] = np.nan
    r = np.asarray(t["R_FEII_UV"]); q = np.quantile(r, [0.25, 0.5, 0.75]); RB = [0.0, *q, np.inf]
    log.append(f"  R_FeII,UV = FE_UV_EW / EW(Mg II broad) quartile edges {q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f}")
    client, cache, rejected = SparclClient(), {}, []
    def not_bal(k):
        if k not in cache:
            row = t[k:k + 1]; tid = int(row["TARGETID"][0]); fetch(row, client)
            if not os.path.exists(path(tid)): cache[k] = False; rejected.append(f"    {tid}: no spectrum in SPARCL"); return False
            res = screen(path(tid)); fl = flagged(res); cache[k] = not fl
            if fl: rejected.append(f"    {tid} (z {row['Z_SYS'][0]:.3f}, S/N {row['SNR_ALL_MEDIAN'][0]:.0f}): " + ", ".join(f"{n} {res[n]:.0f} km/s" for n in fl))
        return cache[k]
    pick, held = grid_pick(t, r, np.asarray(t["FWHM_MGII"]), RB, [1000, 2500, 4000, 6000, 10000], "R_FeII,UV", "FWHM Mg II (km/s)", "{:.2f}", log, ok=not_bal)
    log.append(f"  BAL screen (bal_screen.py: 20-pixel smoothing, run below 0.85 x continuum at least 1500 km/s wide, 3000-25000 km/s blueward of "
               f"C IV, Si IV, Al III, Mg II): {len(cache)} candidates screened, {len(rejected)} rejected and replaced by the next-best object in the cell")
    log += rejected
    return t, pick, held, log

if __name__ == "__main__":
    keys = sys.argv[1:] or ["B", "C"]
    for p in [f"{D}/data/slice{k}_{s}" for k in keys for s in ("sample.fits", "selection_log.txt")]:
        if os.path.exists(p): sys.exit(f"{p} exists: refusing to overwrite")
    for k in keys:
        if k == "B":
            t, pick, held, log = select_B(0.2)
            if len(pick) < 20:
                print(f"slice B: only {len(pick)} training objects with host fraction < 0.2; relaxing to < 0.4")
                t, pick, held, log = select_B(0.4); log.insert(1, "  NOTE: host-fraction cut relaxed from < 0.2 to < 0.4 (fewer than 20 objects at < 0.2)")
        else:
            t, pick, held, log = {"A": select_A, "C": select_C, "D": select_D}[k]()
        finish(t, pick, held, k, log)
