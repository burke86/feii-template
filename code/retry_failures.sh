#!/bin/zsh
# After the refit: refit objects whose line4 fit is clearly worse than their line3 fit (> 1.3x chi2/N) or than BG92,
# with the species-amplitude anchor and a warm start from their own line3 fit (else the reference). 4 at a time.
cd /Users/colinburke/research/feii_template
while pgrep -f "code/run_bridge_batch.sh" >/dev/null; do sleep 30; done
FAIL=($(python3 -I - <<'PY'
import glob, os, pickle
for f in sorted(glob.glob("data/fitopt_line4_*.pkl")):
    o = f.split("line4_")[1][:-4]; L = pickle.load(open(f, "rb")); G = pickle.load(open(f"data/fitopt_bg92_{o}.pkl", "rb"))
    c4 = L["chi2"] / L["n"]; c3 = None
    if os.path.exists(f"data/fitopt_line3_{o}.pkl"):
        P = pickle.load(open(f"data/fitopt_line3_{o}.pkl", "rb")); c3 = P["chi2"] / P["n"]
    if c4 > G["chi2"] / G["n"] or (c3 is not None and c4 > 1.3 * c3): print(o)
PY
))
echo "retrying ${#FAIL} objects: $FAIL"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
STAGE_A="v_b,log_fwhm_b,log_fb,mg_log_f,mg_u_sig,mg_u_shift,log_fn,v_n,log_fwhm_n,log_sp,u_fw1,v_fe,log_fwhm_fe3,v_fe3,log_ho,log_fn_extra"
COMMON=(LO=2200 BOUNDED=1 SRC_BOUNDED=1 BALMER_FIT=1 MINOR_CAP=0.2 MGNA_CAP=0.3 MGWIN=1 LINEWIN=1 MGHB_PRIOR=1 HGHB_PRIOR=1 RESET_LINE_AMPS=1 FE_MGWIN=1 SP_ANCHOR=1 DV=25 PRUNE_KEEP=data/prune_keep.npz FAST_PARAMS=1 STAGE_A_KEYS=$STAGE_A)
n=0
for o in $FAIL; do
  init=full_line_2zone_balmer; [ -f data/fitopt_line3_$o.pkl ] && init=line3_$o
  env $COMMON CONT_FROM=bg92_$o INIT_FROM=$init python3 -I code/fit_opt.py $o line line4r_$o > data/batch/log_line4r_$o.txt 2>&1 &
  n=$((n+1)); (( n % 4 == 0 )) && wait
done; wait
for o in $FAIL; do python3 -I -c "
import pickle; a=pickle.load(open('data/fitopt_line4_$o.pkl','rb')); b=pickle.load(open('data/fitopt_line4r_$o.pkl','rb'))
print('$o: chi2/N first try %.2f -> retry %.2f' % (a['chi2']/a['n'], b['chi2']/b['n']))"; done
echo "retries done $(date '+%I:%M %p')"
