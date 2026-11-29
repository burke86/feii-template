#!/bin/zsh
# After the current batch: fit the expansion sample (data/batch/objects2.txt) with the run-5 configuration,
# 3 shards (a jaxsedfit PR agent may also be running JAX), then retry fits worse than BG92 once from the reference.
cd /Users/colinburke/research/feii_template
while pgrep -f "code/run_bridge_batch.sh" >/dev/null; do sleep 30; done
NEW=($(cat data/batch/objects2.txt)); S1=(); S2=(); S3=(); i=0
for o in $NEW; do case $((i % 3)) in 0) S1+=($o);; 1) S2+=($o);; 2) S3+=($o);; esac; i=$((i+1)); done
for s in 1 2 3; do eval "NTHREADS=2 ./code/run_bridge_batch.sh \$S$s > data/batch/runner6_s$s.out 2>&1 &"; done; wait
echo "expansion fits done $(date '+%I:%M %p'): $(ls data/fitopt_line5_*.pkl | wc -l | tr -d ' ') line5 fits"
