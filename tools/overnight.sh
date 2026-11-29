#!/bin/zsh
# Overnight Fe II training run (2026-11-29). Usage: tools/overnight.sh <tie ratio or "none">
# Order: bridge (train + held out) -> slice C -> slice B -> masked-NMF basis + spectral export ->
# template-mode K selection on held-out objects -> new bridge objects. One JAX job at a time.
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
WIN_C=(1549.06 1640.42 1663.48 1750.26 1817.0 1857.4 1892.03 1908.73)
WIN_B=(6564.61)
step() { echo "$(date '+%I:%M %p') $*" >> $LOG; }
run() { wait_clear; $PY tools/train_batch.py "$@" >> $LOG 2>&1; }
step "start (tie $1)"
run --set bridge_train --set bridge_held_out --label ${L}_bridge $TIE
run --set sliceC_train --set sliceC_held_out --label ${L}_sliceC $TIE --rest-range 1580 5150 \
    --line-list training/linelist_sliceC.npz --extra-windows $WIN_C
run --set sliceB_train --set sliceB_held_out --label ${L}_sliceB $TIE --rest-range 2510 7840 \
    --line-list training/linelist_sliceB.npz --extra-windows $WIN_B
step "basis"
wait_clear; $PY tools/build_basis_run.py $L >> $LOG 2>&1
for K in 2 3 4; do
  B=training/basis/nmf_basis_K$K.npz
  run --set bridge_held_out --label tmplK${K}_bridge $TIE --mode template --basis $B
  run --set sliceC_held_out --label tmplK${K}_sliceC $TIE --mode template --basis $B --rest-range 1580 5150 \
      --line-list training/linelist_sliceC.npz --extra-windows $WIN_C
  run --set sliceB_held_out --label tmplK${K}_sliceB $TIE --mode template --basis $B --rest-range 2510 7840 \
      --line-list training/linelist_sliceB.npz --extra-windows $WIN_B
done
step "new bridge objects"
run --set bridge_new --label ${L}_bridge $TIE
step "done"
