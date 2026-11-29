#!/bin/zsh
# Re-evaluate finished batch fits (no fitting) to save model-consistent per-line intensities (fitopt_lf4_<object>).
cd /Users/colinburke/research/feii_template
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
COMMON=(LO=2200 BOUNDED=1 BALMER_FIT=1 MINOR_CAP=0.2 MGNA_CAP=0.3 MGWIN=1 LINEWIN=1 MGHB_PRIOR=1 HGHB_PRIOR=1 FE_MGWIN=1 DV=25 PRUNE_KEEP=data/prune_keep.npz)
for f in data/fitopt_line4_*.pkl; do o=${f#data/fitopt_line4_}; o=${o%.pkl}
  src=line4_$o; [ -f data/fitopt_line4r_$o.pkl ] && src=line4r_$o
  [ -f data/fitopt_lf4_$o.pkl ] && [ data/fitopt_lf4_$o.pkl -nt data/fitopt_$src.pkl ] && continue
  env $COMMON CONT_FROM=bg92_$o EVAL_ONLY=$src nice -n 10 python3 -I code/fit_opt.py $o line lf4_$o > data/batch/log_lf4_$o.txt 2>&1 || echo "failed $o"
done; echo "evaluated $(ls data/fitopt_lf4_*.pkl | wc -l | tr -d ' ')"
