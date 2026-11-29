#!/bin/zsh
# Fe II training, round 1 continued (2026-11-29). Usage: tools/overnight2.sh <tie ratio or "none">
# Order: slice B -> slice A -> slice D (each waits until its objects are in training/split.json) ->
# masked-NMF basis -> template-mode K = 2, 3, 4 on all held-out objects -> extra bridge objects.
# Resumable: finished fits are skipped. One JAX job at a time.
cd /Users/colinburke/research/feii_template-pkg
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
export PYTHONPATH=/Users/colinburke/research/feii_template-pkg/src:/Users/colinburke/research/jaxsedfit-balmerseries/src
PY=/Users/colinburke/miniforge3/envs/jaxcpu/bin/python
TIE=()
[[ $1 != none ]] && TIE=(--tie $1)
L=learn
LOG=training/overnight_log.txt
wait_clear() {
  while pgrep -f "^[^ ]*python[0-9.]* .*(pytest|fit_opt|validate.py|width_test.py|fit_desi_balmer|fit_sdss_balmer)" >/dev/null || \
        [[ $(memory_pressure | tail -1 | grep -o '[0-9]*') -lt 30 ]]; do sleep 30; done
}
wait_split() {  # wait (up to 6 h) until training/split.json has the given key
  for i in {1..720}; do grep -q "\"$1\"" training/split.json && return 0; sleep 30; done; return 1
}
step() { echo "$(date '+%I:%M %p') $*" >> $LOG; }
run() { wait_clear; $PY tools/train_batch.py "$@" >> $LOG 2>&1; }
WIN_A=(6564.61 8446.36 8500.36 8544.44 8664.52)
WIN_B=(6564.61)
WIN_C=(1549.06 1640.42 1663.48 1750.26 1817.0 1857.4 1892.03 1908.73)
WIN_D=(1215.67 1240.14 1399.8 1549.06 1640.42 1663.48 1750.26 1817.0 1857.4 1892.03 1908.73)
slice_args() {  # extra train_batch arguments for one slice
  case $1 in
    bridge) echo "" ;;
    sliceA) echo "--rest-range 2900 9250 --line-list training/linelist_sliceA.npz --extra-windows $WIN_A" ;;
    sliceB) echo "--rest-range 2510 7840 --line-list training/linelist_sliceB.npz --extra-windows $WIN_B" ;;
    sliceC) echo "--rest-range 1580 5150 --line-list training/linelist_sliceC.npz --extra-windows $WIN_C" ;;
    sliceD) echo "--rest-range 1160 3900 --line-list training/linelist_sliceD.npz --extra-windows $WIN_D" ;;
  esac
}
step "round 1 continued (tie $1): B, A, D, basis, K selection, extra bridge"
for sl in sliceB sliceA sliceD; do
  if wait_split ${sl}_train; then
    run --set ${sl}_train --set ${sl}_held_out --label ${L}_${sl} $TIE ${=$(slice_args $sl)}
  else
    step "$sl not in split.json after 6 h; skipped"
  fi
done
step "basis"
wait_clear; $PY tools/build_basis_run.py $L >> $LOG 2>&1
for K in 2 3 4; do
  B=training/basis/nmf_basis_K$K.npz
  for sl in bridge sliceA sliceB sliceC sliceD; do
    key=${sl}_held_out
    grep -q "\"$key\"" training/split.json || continue
    run --set $key --label tmplK${K}_${sl} $TIE --mode template --basis $B ${=$(slice_args $sl)}
  done
done
step "extra bridge objects"
run --set bridge_new --label ${L}_bridge $TIE
step "done"
