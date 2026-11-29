"""Stream the Wu & Shen (2026) DESI DR1 quasar VAC from the server and keep 0.6 < Z_SYS < 0.75 rows and selected columns.

Never stores the 3.3 GB file: decompresses on the fly and parses fixed-length FITS rows in chunks.
"""
import sys, re, zlib, urllib.request, numpy as np
from astropy.table import Table
URL = "https://ariel.astro.illinois.edu/qsofit/DESI_DR1/desi_dr1_Sep26_z_final.fits.gz"
KEEP = ["SURVEY", "PROGRAM", "HEALPIX", "TARGETID", "OBJID", "RA", "DEC", "Z_SYS", "Z_FIT", "SN_RATIO_CONTI", "SNR_ALL_MEDIAN", "EBV",
        "CONTI_PARA", "FE_UV_EW", "FE_OPT_EW", "LOGL2500", "LOGL3000", "LOGL4200", "LOGL5100", "FRAC_HOST_4200", "FRAC_HOST_5100",
        "HBETA_BR", "HBETA_BR_ERR", "MGII_BR", "OIII5007", "HGAMMA", "HDELTA", "LOGLBOL", "LOGMBH", "LOGLLEDD_RATIO", "BAL_FLAG"]
ZLO, ZHI = 0.6, 0.75
r = urllib.request.urlopen(URL, timeout=300); dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
buf = b""
def fill(n):
    global buf
    while len(buf) < n:
        chunk = r.read(1 << 20)
        if not chunk: break
        buf += dec.decompress(chunk)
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
out, done, CH = [], 0, 20000
while done < nrows:
    n = min(CH, nrows - done); fill(n * rowlen)
    rows = np.frombuffer(buf[:n * rowlen], dtype=dtype); buf = buf[n * rowlen:]
    z = rows["Z_SYS"]; sel = (z > ZLO) & (z < ZHI)
    if sel.any(): out.append(np.array(rows[KEEP][sel]))
    done += n
    if done % 200000 == 0: print(f"{done}/{nrows} rows, kept {sum(len(o) for o in out)}", flush=True)
t = Table(np.concatenate(out))
for c in ("SURVEY", "PROGRAM", "OBJID"): t[c] = np.char.strip(np.char.decode(t[c]))
t.write(sys.argv[1], overwrite=True)
print(f"done: {len(t)} spectra at {ZLO} < z < {ZHI} written to {sys.argv[1]}")
