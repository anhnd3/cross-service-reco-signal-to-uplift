#!/usr/bin/env bash
# Sequential overnight queue (plan 20.2 / 21.2): one job at a time, each through run_guarded (28 GB) and /usr/bin/time -v.
# artifacts/m2b/<stage>.{log,time,done|failed}. A failed stage (after one retry) stops only the stages that depend on it.
cd "$(dirname "$0")/.." || exit 1
D=artifacts/m2b
mkdir -p $D

# stage NAME "DEP1 DEP2" -- command...
stage() {
  local name=$1 deps=$2; shift 3
  [[ -f $D/$name.done ]] && return 0
  for d in $deps; do
    if [[ -f $D/$d.failed || ! -f $D/$d.done ]]; then echo "skip $name: dependency $d not done" | tee -a $D/queue.log; echo "dependency $d" > $D/$name.failed; return 0; fi
  done
  rm -f $D/$name.failed
  for attempt in 1 2; do
    echo "$(date +%T) start $name (attempt $attempt)" | tee -a $D/queue.log
    /usr/bin/time -v -o $D/$name.time python3 scripts/run_guarded.py --limit-gb 28 -- "$@" > $D/$name.log 2>&1
    local rc=$?
    if [[ $rc -eq 0 ]]; then touch $D/$name.done; echo "$(date +%T) done $name" | tee -a $D/queue.log; return 0; fi
    echo "$(date +%T) $name exit $rc" | tee -a $D/queue.log
    [[ $rc -eq 137 ]] && break   # RSS guard: a retry would fail the same way; recorded as failed
  done
  echo "exit $rc, see $D/$name.log" > $D/$name.failed
}

until [[ -f $D/queue1.done ]]; do sleep 30; done

# 11. manifest, 14. build (interim, index, samples), 13. probe / gate G-R, 14. features, 15. R-val (val only; Zvuk -> MegaMarket)
stage r11_manifest "" -- uv run csr replication manifest
stage r14a_interim "" -- uv run csr replication interim
stage r14b_index "r14a_interim" -- uv run csr replication index
stage r14c_samples "r14b_index" -- uv run csr replication samples --split train,val
stage r13_probe "r14c_samples" -- uv run csr replication probe
stage r14d_features "r13_probe" -- uv run csr replication features --split train,val
stage r15_val "r14d_features" -- uv run csr replication run --n-trials 50 --n-boot 1000
echo "$(date +%T) queue 2 finished" | tee -a $D/queue.log
touch $D/queue2.done
