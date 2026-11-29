#!/bin/zsh
# After the refit and retries: test the H-beta-shaped broad Mg II plus the Ti II / Cr II rendered-flux cap on 8 objects (4 at a time), warm-started from their fits.
cd /Users/colinburke/research/feii_template
while pgrep -f "code/run_bridge_batch.sh|code/retry_failures.sh" >/dev/null; do sleep 30; done
OBJS=(09d2a2d9 b39627323707753418 b39627502364135718 b39627515433587585 b39627526867262895 b39627539500500995 b39627588334782467 b39627607381118183)
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
STAGE_A="mg_log_ftot,mg_log_scale,v_mg,log_fn,log_fb,v_b,log_fwhm_b,log_sp"
COMMON=(LO=2200 BOUNDED=1 SRC_BOUNDED=1 BALMER_FIT=1 MINOR_CAP=0.2 MINOR_FLUX_CAP=0.2 MGNA_CAP=0.3 MGWIN=1 LINEWIN=1 HGHB_PRIOR=1 FE_MGWIN=1 SP_ANCHOR=1 MG_HBSHAPE=1 DV=25 PRUNE_KEEP=data/prune_keep.npz FAST_PARAMS=1 STAGE_A_KEYS=$STAGE_A)
n=0
for o in $OBJS; do
  src=line4_$o; [ -f data/fitopt_line4r_$o.pkl ] && src=line4r_$o
  env $COMMON CONT_FROM=bg92_$o INIT_FROM=$src python3 -I code/fit_opt.py $o line mghb_$o > data/batch/log_mghb_$o.txt 2>&1 &
  n=$((n+1)); (( n % 4 == 0 )) && wait
done; wait
for o in $OBJS; do python3 -I - <<PY
import os, pickle, re, numpy as np
src = "line4r_$o" if os.path.exists("data/fitopt_line4r_$o.pkl") else "line4_$o"
a = pickle.load(open(f"data/fitopt_{src}.pkl", "rb")); b = pickle.load(open("data/fitopt_mghb_$o.pkl", "rb")); g = pickle.load(open("data/fitopt_bg92_$o.pkl", "rb"))
t = open("data/batch/log_mghb_$o.txt").read(); m = re.findall(r"width scale ([\d.]+), offset (-?\d+)", t); rf = re.findall(r"rendered flux / Fe II \(2250-5850 A\): (.*)", t)
core = lambda f: f["fe_TiII"][np.abs(f["w"] - 2798.75) < 47].mean()
print(f"$o: chi2/N {a['chi2']/a['n']:.3f} -> {b['chi2']/b['n']:.3f} | Mg II flux {a['mg_flux']:.0f} -> {b['mg_flux']:.0f} (BG92 {g['mg_flux']:.0f}) | FWHM {a['mg_fwhm']:.0f} -> {b['mg_fwhm']:.0f} (BG92 {g['mg_fwhm']:.0f}) | Ti II core {core(a):.1f} -> {core(b):.1f} | scale, offset {m[-1] if m else '?'} | rendered/Fe II {rf[-1] if rf else '?'}")
PY
done
echo "Mg II test done $(date '+%I:%M %p')"
