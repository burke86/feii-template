#!/bin/zsh
# Wait for the batch shards, then test the general line-window rule + H-gamma/H-beta prior on two objects (in parallel).
cd /Users/colinburke/research/feii_template

export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=3"
STAGE_A="v_b,log_fwhm_b,log_fb,mg_log_f,mg_u_sig,mg_u_shift,log_fn,v_n,log_fwhm_n,log_sp,u_fw1,v_fe,log_fwhm_fe3,v_fe3,log_ho,log_fn_extra"
for o in b39627758183125422 09d2a2d9; do
  env LO=2200 BOUNDED=1 SRC_BOUNDED=1 BALMER_FIT=1 MINOR_CAP=0.2 MGNA_CAP=0.3 MGWIN=1 LINEWIN=1 MGHB_PRIOR=1 HGHB_PRIOR=1 DV=25 PRUNE_KEEP=data/prune_keep.npz FAST_PARAMS=1 STAGE_A_KEYS=$STAGE_A CONT_FROM=bg92_$o INIT_FROM=full_line_2zone_balmer python3 -I code/fit_opt.py $o line lw_$o > data/batch/log_lw_$o.txt 2>&1 &
done; wait
for o in b39627758183125422 09d2a2d9; do python3 -I - <<PY
import pickle, re, numpy as np
a = pickle.load(open("data/fitopt_line3_$o.pkl", "rb")); b = pickle.load(open("data/fitopt_lw_$o.pkl", "rb"))
t = open("data/batch/log_lw_$o.txt").read(); hg = re.findall(r"H-gamma / H-beta flux ratio: ([\d.]+)", t)
w = b["w"]; k = (w > 4300) & (w < 4400); k5 = (w > 5000) & (w < 5500)
c5 = lambda f: np.mean(((f["y"] - f["model"]) / f["sig"])[(f["w"] > 5000) & (f["w"] < 5500)] ** 2)
print(f"$o: chi2/N {a['chi2']/a['n']:.3f} -> {b['chi2']/b['n']:.3f} | 5000-5500 {c5(a):.2f} -> {c5(b):.2f} | Ti II peak 4300-4400: {a['fe_TiII'][(a['w']>4300)&(a['w']<4400)].max():.1f} -> {b['fe_TiII'][k].max():.1f} | Hg/Hb {hg[-1] if hg else '?'} | Mg II {a['mg_flux']:.0f} -> {b['mg_flux']:.0f}")
PY
done
