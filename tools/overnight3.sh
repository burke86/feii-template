#!/bin/zsh
# Fe II training, round 1 (spectral basis version, 2026-11-29). Usage: tools/overnight3.sh <tie ratio or "none">
# Order: finish slice B -> slice A -> slice D (learning fits, resumable) -> spectral bases (all metal species,
# called Fe II in jaxsedfit; K = 3, 4, 6) -> K selection in plain jaxsedfit (composite once, then each K, on the
# held-out objects of all slices plus SDSS J014942) -> extra bridge objects. One JAX job at a time.
cd /Users/colinburke/research/feii_template-pkg
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
PKG=/Users/colinburke/research/feii_template-pkg/src
TRAIN_PATH=$PKG:/Users/colinburke/research/jaxsedfit-balmerseries/src      # learning fits: jaxsedfit PR #183
BASIS_PATH=$PKG:/Users/colinburke/research/jaxsedfit-feiibasis/src         # basis fits: jaxsedfit agent/feii-basis
PY=/Users/colinburke/miniforge3/envs/jaxcpu/bin/python
TIE=()
[[ $1 != none ]] && TIE=(--tie $1)
L=learn
LOG=training/overnight_log.txt
wait_clear() {
  while pgrep -f "^[^ ]*python[0-9.]* .*(pytest|fit_opt|validate.py|width_test.py|train_batch.py|fit_desi_balmer|fit_sdss_balmer)" >/dev/null || \
        [[ $(memory_pressure | tail -1 | grep -o '[0-9]*') -lt 30 ]]; do sleep 30; done
}
step() { echo "$(date '+%I:%M %p') $*" >> $LOG; }
train() { wait_clear; PYTHONPATH=$TRAIN_PATH $PY tools/train_batch.py "$@" >> $LOG 2>&1; }
WIN_A=(6564.61 8446.36 8500.36 8544.44 8664.52)
WIN_B=(6564.61)
WIN_D=(1215.67 1240.14 1399.8 1549.06 1640.42 1663.48 1750.26 1817.0 1857.4 1892.03 1908.73)
step "round 1, spectral-basis driver (tie $1): finish B, A, D, spectral bases, K selection in jaxsedfit, extra bridge"
train --set sliceB_train --set sliceB_held_out --label ${L}_sliceB $TIE --rest-range 2510 7840 \
      --line-list training/linelist_sliceB.npz --extra-windows $WIN_B
train --set sliceA_train --set sliceA_held_out --label ${L}_sliceA $TIE --rest-range 2900 9250 \
      --line-list training/linelist_sliceA.npz --extra-windows $WIN_A
train --set sliceD_train --set sliceD_held_out --label ${L}_sliceD $TIE --rest-range 1160 3900 \
      --line-list training/linelist_sliceD.npz --extra-windows $WIN_D
step "spectral bases"
FITS=$(PYTHONPATH=$PKG python3 -I tools/training_fit_list.py)
for K in 3 4 6; do
  PYTHONPATH=$BASIS_PATH $PY tools/build_spectral_basis.py training/basis/feii_desi_nmf_spectral_K$K.npz --k $K \
      --fits ${=FITS} >> $LOG 2>&1
done
step "K selection in jaxsedfit"
ARGS=$(PYTHONPATH=$PKG $PY tools/kselect_args.py)
first=""
for K in 3 4 6; do
  wait_clear
  reuse=()
  [[ -n $first ]] && reuse=(--reuse-composite $first)
  PYTHONPATH=$BASIS_PATH $PY tools/basis_validate.py --basis training/basis/feii_desi_nmf_spectral_K$K.npz \
      --out validation/kselect_K$K $reuse ${=ARGS} >> $LOG 2>&1
  PYTHONPATH=$BASIS_PATH $PY tools/plot_basis_validate.py --dir validation/kselect_K$K >> $LOG 2>&1
  first=validation/kselect_K$K
done
step "extra bridge objects"
train --set bridge_new --label ${L}_bridge $TIE
step "done"
