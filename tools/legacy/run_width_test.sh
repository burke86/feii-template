#!/bin/zsh
# 8-object metal-width test on the jaxsedfit PR #183 branch: no tie, then tie 0.75. One job at a time.
cd /Users/colinburke/research/feii_template-pkg
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
export PYTHONPATH=/Users/colinburke/research/feii_template-pkg/src:/Users/colinburke/research/jaxsedfit-balmerseries/src
PY=/Users/colinburke/miniforge3/envs/jaxcpu/bin/python
wait_clear() {
  while pgrep -f "^[^ ]*python[0-9.]* .*(pytest|fit_opt|validate.py|width_test.py|fit_desi_balmer|fit_sdss_balmer)" >/dev/null || \
        [[ $(memory_pressure | tail -1 | grep -o '[0-9]*') -lt 30 ]]; do sleep 30; done
}
mkdir -p validation/width_test
for job in "notie" "tie075 0.75"; do
  label=${job%% *}; tie=${job#* }
  wait_clear
  echo "$(date '+%I:%M %p') start $label"
  if [[ $label == notie ]]; then
    $PY tools/width_test.py --label $label > validation/width_test/log_$label.txt 2>&1
  else
    $PY tools/width_test.py --label $label --tie $tie > validation/width_test/log_$label.txt 2>&1
  fi
  echo "$(date '+%I:%M %p') $label exit=$? $(tail -1 validation/width_test/log_$label.txt)"
done
