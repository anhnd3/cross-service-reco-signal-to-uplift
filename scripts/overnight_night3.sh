#!/usr/bin/env bash
# Queue 3 (plan 27.3): GRU tuning, locked before it ran. Waits for queue 2 (bonus tail) to finish, then runs ALONE on the GPU:
# gru_tune -> refit 3 seeds (gru, gru_tgt) + E1.6b -> hybrid A1 (cross-fitted, in-sample control, late fusion weight from inner-val) -> report -> G2d.
# The G2d of the tuned run is evaluated once, with the old rule (delta_min 6.4%, or the sign of E1.11 differs from LightGBM).
# The untuned results stay in artifacts/m2b/trackm and docs/results/trackm_report.md (reported, and recorded under Deviations in the prereg).
cd "$(dirname "$0")/.." || exit 1
D=artifacts/m2b
T=$D/trackm_tuned
LOG=$D/queue2.log
mkdir -p "$T"

stage() {
  local name=$1 deps=$2; shift 3
  [[ -f $D/$name.done ]] && return 0
  for d in $deps; do
    if [[ -f $D/$d.failed || ! -f $D/$d.done ]]; then
      echo "skip $name: dependency $d not done" | tee -a "$LOG"; echo "dependency $d" > "$D/$name.failed"; return 0
    fi
  done
  rm -f "$D/$name.failed"
  local rc
  for attempt in 1 2; do
    echo "$(date +%T) start $name (attempt $attempt)" | tee -a "$LOG"
    /usr/bin/time -v -o "$D/$name.time" python3 scripts/run_guarded.py --limit-gb 28 -- "$@" > "$D/$name.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 ]]; then touch "$D/$name.done"; echo "$(date +%T) done $name" | tee -a "$LOG"; return 0; fi
    echo "$(date +%T) $name exit $rc" | tee -a "$LOG"
    [[ $rc -eq 137 ]] && break
  done
  echo "exit $rc, see $D/$name.log: $(grep -E '^[A-Za-z]*(Error|Exception)|Error:' "$D/$name.log" | tail -1)" > "$D/$name.failed"
}

# queue 2 must be over: the tuning runs alone (cost measurement), and the bonus tail is lower priority
until [[ -f $D/queue2.done ]]; do sleep 30; done
echo "$(date +%T) queue 3 start (GRU tuning, GPU alone)" | tee -a "$LOG"

stage n3_gru_tune "" -- uv run csr adoption trackm-gru-tune --tier S2 --outcomes A1,B1,B2 --budget-h 3.5 --out $T/gru_tuned_params.json
for f in $D/trackm/preds_lgbm_*_s17.parquet $D/trackm/lgbm_*_s17.json; do cp -n "$f" "$T/"; done   # the LightGBM reference is the same rows and protocol
stage n3_gru_tuned "n3_gru_tune" -- uv run csr adoption trackm-gru --tier S2 --outcomes A1,B1,B2 --seeds 17,23,42 --variants gru,gru_tgt --params $T/gru_tuned_params.json --require-cuda --out $T
stage n3_e16b_tuned "n3_gru_tune" -- uv run csr adoption trackm-gru --tier S2 --outcomes A1,B1,B2 --seeds 17 --variants gru_shuf --params $T/gru_tuned_params.json --require-cuda --out $T
stage n3_hybrid_tuned "n3_gru_tune" -- uv run csr adoption trackm-hybrid --tier S2 --outcome A1 --seed 17 --n-boot 1000 --params $T/gru_tuned_params.json --require-cuda --out $T
stage n3_report_tuned "n3_gru_tuned" -- uv run csr adoption trackm-report --outcomes A1,B1,B2 --seed 17 --n-boot 1000 --d $T --report docs/results/trackm_tuned_report.md

echo "$(date +%T) queue 3 finished" | tee -a "$LOG"
touch "$D/queue3.done"
