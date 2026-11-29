#!/bin/zsh
# Bridge-sample batch: for each object, (1) BG92 + UV fit for the continuum, (2) the line model on that continuum
# (Balmer edge fitted, Ti II / Cr II capped at 0.2 x Fe II, narrow Mg II capped at 0.3 x broad, edge ties, bounded
# widths), started from the reference object's term strengths with staged release. One fit at a time. Resumable.
cd /Users/colinburke/research/feii_template
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
DROP=(b39633507353365897 b39628517146628054)   # strong narrow absorbers / possible LoBAL
OBJS=(09d2a2d9 $(ls data/b*.pkl | sed 's#data/##; s#.pkl##'))
STAGE_A="v_b,log_fwhm_b,log_fb,mg_log_f,mg_u_sig,mg_u_shift,log_fn,v_n,log_fwhm_n,log_sp,u_fw1,v_fe,log_fwhm_fe3,v_fe3,log_ho,log_fn_extra"
COMMON=(LO=2200 BOUNDED=1 SRC_BOUNDED=1 BALMER_FIT=1 MINOR_CAP=0.2 UNFIT_TIE=1 TERM_SIG_MINOR=1.0 MGNA_CAP=0.3 STAGE_A_KEYS=$STAGE_A)
for o in $OBJS; do
  (( ${DROP[(Ie)$o]} )) && continue
  t0=$(date +%s)
  [ -f data/fitopt_bg92_$o.pkl ] || env LO=2200 python3 -I code/fit_opt.py $o bg92 bg92_$o > data/batch/log_bg92_$o.txt 2>&1
  if [ ! -f data/fitopt_line_$o.pkl ]; then
    init=line_09d2a2d9; [ $o = 09d2a2d9 ] && init=full_line_1zone_refit
    env $COMMON CONT_FROM=bg92_$o INIT_FROM=$init python3 -I code/fit_opt.py $o line line_$o > data/batch/log_line_$o.txt 2>&1
  fi
  echo "$(date '+%I:%M %p') $o ($(( $(date +%s) - t0 )) s): $(grep -h 'chi2/n' data/batch/log_bg92_$o.txt | sed 's/|.*//') || $(grep -h -E '^line_|Balmer-edge|5000-5500' data/batch/log_line_$o.txt | tr '\n' ' ' | cut -c1-260)" >> data/batch/summary.txt
done
echo "batch done $(date '+%I:%M %p')" >> data/batch/summary.txt
