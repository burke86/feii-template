#!/bin/zsh
# Bridge-sample batch: for each object, (1) BG92 + UV fit for the continuum, (2) the line model on that continuum
# in the fast configuration (one zone, 25 km/s grid, pruned line list, fewer free parameters, Balmer edge fitted,
# Ti II / Cr II capped at 0.2 x Fe II (amplitude and rendered flux), narrow Mg II cap 0.3, H-beta-shaped broad Mg II, window rule under Mg II, H-beta, H-gamma, H-delta and
# He II, Mg II/H-beta width prior, broad H-gamma/H-beta flux prior),
# warm-started from the best reference fit with staged release. One fit at a time. Resumable.
# Usage: run_bridge_batch.sh [object names...]   (default: reference + all bridge objects)
cd /Users/colinburke/research/feii_template
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=${NTHREADS:-4}"
DROP=(b39633507353365897 b39628517146628054)   # strong narrow absorbers / possible LoBAL
OBJS=(09d2a2d9 $(ls data/b*.pkl | sed 's#data/##; s#.pkl##'))
[ $# -gt 0 ] && OBJS=($@)
STAGE_A="v_b,log_fwhm_b,log_fb,mg_log_ftot,mg_log_scale,v_mg,log_fn,v_n,log_fwhm_n,log_sp,u_fw1,v_fe,log_fwhm_fe3,v_fe3,log_ho,log_fn_extra"
COMMON=(LO=2200 BOUNDED=1 SRC_BOUNDED=1 BALMER_FIT=1 MINOR_CAP=0.2 MINOR_FLUX_CAP=0.2 MGNA_CAP=0.3 MGWIN=1 LINEWIN=1 HGHB_PRIOR=1 RESET_LINE_AMPS=1 FE_MGWIN=1 SP_ANCHOR=1 MG_HBSHAPE=1 DV=25 PRUNE_KEEP=data/prune_keep.npz FAST_PARAMS=1 STAGE_A_KEYS=$STAGE_A)
for o in $OBJS; do
  (( ${DROP[(Ie)$o]} )) && continue
  t0=$(date +%s)
  [ -f data/fitopt_bg92_$o.pkl ] || env LO=2200 python3 -I code/fit_opt.py $o bg92 bg92_$o > data/batch/log_bg92_$o.txt 2>&1
  if [ ! -f data/fitopt_line5_$o.pkl ]; then
    init=full_line_2zone_balmer; [ -f data/fitopt_line3_$o.pkl ] && init=line3_$o
    nn=$(awk -v o=$o '$1 == o {print $2}' data/batch/init_map.txt 2>/dev/null); [ -n "$nn" ] && [ -f data/fitopt_$nn.pkl ] && init=$nn
    env $COMMON CONT_FROM=bg92_$o INIT_FROM=$init python3 -I code/fit_opt.py $o line line5_$o > data/batch/log_line5_$o.txt 2>&1
  fi
  echo "$(date '+%I:%M %p') $o ($(( $(date +%s) - t0 )) s): $(grep -h 'chi2/n' data/batch/log_bg92_$o.txt | sed 's/|.*//') || $(grep -h -E '^line5_|Balmer-edge|5000-5500' data/batch/log_line5_$o.txt | tr '\n' ' ' | cut -c1-260)" >> data/batch/summary5.txt
done
echo "batch done $(date '+%I:%M %p')" >> data/batch/summary5.txt
