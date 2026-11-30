#!/bin/zsh
# Run the whole Fe II basis training, resumably, one fitting process at a time.
#
#   tools/run_training.sh                 # all slices, bases K = 3 4 6, K selection
#   SLICES="sliceB sliceA" tools/run_training.sh
#
# Settings (environment variables, with defaults):
#   FEII_SPECTRA   directory of the spectrum pickles (spectra)
#   DSPS_SSP_FN    DSPS SSP library for jaxsedfit's host model (tempdata.h5)
#   SLICES         slices to fit (bridge sliceA sliceB sliceC sliceD)
#   KS             basis sizes (3 4 6)
#   TIE            metal width tie to broad H-beta (0.75; 0 disables)
# Each step skips what is already done, so the script can be stopped and restarted.
# Output: training/learn_<slice>/ (fits + summary.jsonl), training/basis/feii_basis_K<K>.npz,
# validation/kselect/ (summary_table.txt and figures per K), and all of it in one file,
# training/training_results.h5. Log: training/run_training.log.
set -e
cd "$(dirname "$0")/.."
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2}"
export FEII_SPECTRA="${FEII_SPECTRA:-spectra}" DSPS_SSP_FN="${DSPS_SSP_FN:-tempdata.h5}"
SLICES=(${=${SLICES:-bridge sliceA sliceB sliceC sliceD}})
KS=(${=${KS:-3 4 6}})
TIE="${TIE:-0.75}"
LOG=training/run_training.log
say() { echo "$(date '+%I:%M %p') $*" | tee -a $LOG; }
say "start: slices ${SLICES[*]}, K ${KS[*]}, tie $TIE, spectra $FEII_SPECTRA"
for s in $SLICES; do
  say "learning fits: $s"
  feii-train $s --tie $TIE >> $LOG 2>&1
done
say "spectral bases"
feii-basis --k $KS >> $LOG 2>&1
say "K selection in jaxsedfit"
feii-kselect --k $KS >> $LOG 2>&1
say "export"
feii-export >> $LOG 2>&1
say "done; send training/training_results.h5 and training/run_training.log"
