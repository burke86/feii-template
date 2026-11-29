"""Stream the Wu & Shen (2026) DESI DR1 quasar VAC once and keep the requested redshift slices with the bridge columns.

Slice A is 0.05 < Z_SYS < 0.25, slice B is 0.25 < Z_SYS < 0.45, slice C is 0.9 < Z_SYS < 1.3 and slice D is
1.5 < Z_SYS < 2.2. The A and D tables also keep the far-UV continuum and line columns (LOGL1350, LOGL1700, CIV,
SIIV_OIV, CIII_BR, HALPHA_BR, ...); the B and C tables were written before these columns were added. Same parser as stream_vac.py. The 3.3 GB file is never
stored. If the connection drops, the stream resumes with an HTTP Range request at the last compressed byte read (the
decompressor state stays in memory), up to MAXTRY times.
Usage: python stream_vac_slices.py [slice keys]   (default B C: writes data/vac_sliceB_z025_045.fits and
       data/vac_sliceC_z090_130.fits; "A D" writes data/vac_sliceA_z005_025.fits and data/vac_sliceD_z150_220.fits)
"""
import os, re, sys, time, zlib, urllib.request, numpy as np
from astropy.table import Table
URL = "https://ariel.astro.illinois.edu/qsofit/DESI_DR1/desi_dr1_Sep26_z_final.fits.gz"
KEEP = ["SURVEY", "PROGRAM", "HEALPIX", "TARGETID", "OBJID", "RA", "DEC", "Z_SYS", "Z_FIT", "SN_RATIO_CONTI", "SNR_ALL_MEDIAN", "EBV",
        "CONTI_PARA", "FE_UV_EW", "FE_OPT_EW", "LOGL2500", "LOGL3000", "LOGL4200", "LOGL5100", "FRAC_HOST_4200", "FRAC_HOST_5100",
        "HBETA_BR", "HBETA_BR_ERR", "MGII_BR", "OIII5007", "HGAMMA", "HDELTA", "LOGLBOL", "LOGMBH", "LOGLLEDD_RATIO", "BAL_FLAG"]
EXTRA = ["LOGL1350", "LOGL1700", "HALPHA_BR", "MGII", "CIII_BR", "ALIII1857", "CIV", "HEII1640", "SIIV_OIV", "CIV_FWHM_MOD",
         "CIV_STAT", "MgII_STAT", "Ha_STAT", "Hb_STAT"]  # kept for slices A and D only
D = "/Users/colinburke/research/feii_template/data"
ALL = {"A": (0.05, 0.25, f"{D}/vac_sliceA_z005_025.fits"), "B": (0.25, 0.45, f"{D}/vac_sliceB_z025_045.fits"),
       "C": (0.9, 1.3, f"{D}/vac_sliceC_z090_130.fits"), "D": (1.5, 2.2, f"{D}/vac_sliceD_z150_220.fits")}
SLICES = {k: ALL[k] for k in (sys.argv[1:] or ["B", "C"])}
COLS = {k: KEEP + (EXTRA if k in "AD" else []) for k in SLICES}
for _, (_, _, path) in SLICES.items():
    if os.path.exists(path): sys.exit(f"{path} exists: refusing to overwrite")
MAXTRY = 4
dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
state = dict(r=None, nread=0, tries=0)
def open_stream():
    req = urllib.request.Request(URL)
    if state["nread"]: req.add_header("Range", f"bytes={state['nread']}-")
    state["r"] = urllib.request.urlopen(req, timeout=300)
    if state["nread"] and state["r"].status != 206: raise RuntimeError("server ignored the Range request: cannot resume")
def read_chunk():
    while True:
        try:
            if state["r"] is None: open_stream()
            chunk = state["r"].read(1 << 20); state["nread"] += len(chunk); return chunk
        except Exception as e:  # network error: resume from the last compressed byte
            state["tries"] += 1; state["r"] = None
            if state["tries"] > MAXTRY: raise
            print(f"stream error at {state['nread']} bytes ({e!r}); retry {state['tries']}/{MAXTRY} in 30 s", flush=True); time.sleep(30)
buf = b""
def fill(n):
    global buf
    parts = [buf]; have = len(buf)
    while have < n:
        chunk = read_chunk()
        if not chunk: break
        p = dec.decompress(chunk); parts.append(p); have += len(p)
    buf = b"".join(parts)
fill(200000)
cards = [buf[i:i + 80].decode("ascii", "replace") for i in range(0, 200000, 80)]
ends = [i for i, c in enumerate(cards) if c.startswith("END ")]
data_start = ((ends[1] // 36) + 1) * 36 * 80
th = cards[((ends[0] // 36) + 1) * 36: ends[1]]
get = lambda key: int(next(c for c in th if c.startswith(key.ljust(8)))[10:30])
rowlen, nrows = get("NAXIS1"), get("NAXIS2")
names, forms = {}, {}
for c in th:
    m = re.match(r"(TTYPE|TFORM)(\d+)\s*=\s*'([^']*)'", c)
    if m: (names if m.group(1) == "TTYPE" else forms)[int(m.group(2))] = m.group(3).strip()
CODE = {"A": "S", "J": ">i4", "K": ">i8", "D": ">f8", "E": ">f4", "I": ">i2", "L": "S1", "B": "u1"}
dt = []
for i in sorted(names):
    m = re.match(r"(\d*)([A-Z])", forms[i]); rep = int(m.group(1) or 1); code = m.group(2)
    dt.append((names[i], f"S{rep}") if code == "A" else ((names[i], CODE[code], (rep,)) if rep > 1 else (names[i], CODE[code])))
dtype = np.dtype(dt); assert dtype.itemsize == rowlen, (dtype.itemsize, rowlen)
buf = buf[data_start:]
out, done, CH = {k: [] for k in SLICES}, 0, 20000
t0 = time.time()
while done < nrows:
    n = min(CH, nrows - done); fill(n * rowlen)
    if len(buf) < n * rowlen: raise RuntimeError(f"stream ended early at row {done} of {nrows}")
    rows = np.frombuffer(buf[:n * rowlen], dtype=dtype); buf = buf[n * rowlen:]
    z = rows["Z_SYS"]
    for k, (lo, hi, _) in SLICES.items():
        sel = (z > lo) & (z < hi)
        if sel.any(): out[k].append(np.array(rows[COLS[k]][sel]))
    done += n
    if done % 200000 == 0:
        print(f"{done}/{nrows} rows, kept " + ", ".join(f"{k} {sum(len(o) for o in v)}" for k, v in out.items()) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
for k, (lo, hi, path) in SLICES.items():
    t = Table(np.concatenate(out[k]))
    for c in ("SURVEY", "PROGRAM", "OBJID"): t[c] = np.char.strip(np.char.decode(t[c]))
    t.write(path)
    print(f"done: {len(t)} spectra at {lo} < z < {hi} written to {path}")
