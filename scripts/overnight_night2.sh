#!/usr/bin/env bash
# Queue 2 (plan 25.4, 26): q00 -> E1.5 (already done standalone: the stage is a no-op) -> LightGBM Q2/Q5/Q6 reference on S4 rows
# -> GRU S4 seed 17 (alone) -> E1.6b -> hybrid -> Track M report + G2d -> GRU seeds 23, 42 -> bonus tail (CatBoost, transfer cells: seeds 23, 42).
# One job at a time. A failed stage (after one retry) skips only its dependents; a hard failure (red tests) stops the queue.
#
#   MODE=real  bash scripts/overnight_night2.sh [--no-gru]   # S4 = tier S2, 3 outcomes, 12 epochs max
#   MODE=smoke bash scripts/overnight_night2.sh [--no-gru]   # preflight: S1, 2 outcomes, 2 epochs, 20 replicates, everything under artifacts/smoke_n2
cd "$(dirname "$0")/.." || exit 1
MODE=${MODE:-real}
GRU=1; [[ ${1:-} == --no-gru ]] && GRU=0

if [[ $MODE == smoke ]]; then
  export CSR_SMOKE=$PWD/artifacts/smoke_n2
  D=$CSR_SMOKE/artifacts/m2b
  TM_TIER=S1; OUTS=A1,B1; EP=2; NB=20; TIER=S1; CBB=2; BNB=20
  P=$PWD/artifacts/smoke/artifacts/m2b/tuned_params.json; PM=$PWD/artifacts/smoke/artifacts/m2b/tuned_params_m2c.json; PCB=$PWD/artifacts/smoke/artifacts/m2b/tuned_params_cb.json
else
  D=artifacts/m2b
  TM_TIER=S2; OUTS=A1,B1,B2; EP=12; NB=1000; TIER=S3; BNB=50
  P=$D/tuned_params.json; PM=$D/tuned_params_m2c.json; PCB=$D/tuned_params_cb.json
fi
mkdir -p "$D"
LOG=$D/queue2.log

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

echo "$(date +%T) queue 2 start (MODE=$MODE, gru=$GRU)" | tee -a "$LOG"
if [[ $MODE == smoke ]]; then touch "$D/n2_q00_pytest.done"; echo "(smoke: tests run by hand)" > "$D/n2_q00_pytest.log"
else
  stage n2_q00_pytest "" -- uv run pytest -q -x
  [[ -f $D/n2_q00_pytest.done ]] || { echo "tests red: queue stopped" | tee -a "$LOG"; exit 2; }
fi
[[ $MODE == smoke ]] && stage n2_e15 "n2_q00_pytest" -- uv run csr adoption e15-budget --tier-train S1 --tier-eval S1 --ns 20 --n-boot 20 --outcomes A1 \
  || { [[ -f $D/q12_e15.done ]] && touch "$D/n2_e15.done"; }

if [[ $GRU == 1 ]]; then
  stage n2_lgbm_ref "n2_q00_pytest" -- uv run csr adoption trackm-lgbm --tier $TM_TIER --outcomes $OUTS --seed 17
  stage n2_gru_s17 "n2_q00_pytest" -- uv run csr adoption trackm-gru --tier $TM_TIER --outcomes $OUTS --seeds 17 --variants gru,gru_tgt --max-epochs $EP
  stage n2_e16b_shuffle "n2_gru_s17" -- uv run csr adoption trackm-gru --tier $TM_TIER --outcomes $OUTS --seeds 17 --variants gru_shuf --max-epochs $EP
  stage n2_hybrid_a1 "n2_lgbm_ref" -- uv run csr adoption trackm-hybrid --tier $TM_TIER --outcome A1 --seed 17 --n-boot $NB
  stage n2_trackm_report "n2_lgbm_ref n2_gru_s17" -- uv run csr adoption trackm-report --outcomes $OUTS --seed 17 --n-boot $NB
  stage n2_gru_s23 "n2_gru_s17" -- uv run csr adoption trackm-gru --tier $TM_TIER --outcomes $OUTS --seeds 23 --variants gru,gru_tgt --max-epochs $EP
  stage n2_gru_s42 "n2_gru_s17" -- uv run csr adoption trackm-gru --tier $TM_TIER --outcomes $OUTS --seeds 42 --variants gru,gru_tgt --max-epochs $EP
  stage n2_trackm_report_final "n2_trackm_report" -- uv run csr adoption trackm-report --outcomes $OUTS --seed 17 --n-boot $NB
fi

# ---- bonus tail: only seeds, same protocol and tuned parameters as seed 17 (CatBoost on CPU like the original run; GPU would need the same device)
[[ $MODE == smoke ]] && [[ ! -f $P ]] && { echo "smoke params missing ($P)" | tee -a "$LOG"; }
for S in 23 42; do
  stage n2_cb_s$S "n2_q00_pytest" -- uv run csr adoption run --model catboost --tier $TIER --arms q2_act_tgt,q5_all_tab --neg-w 0.1 --seed $S --n-boot $BNB --params "$PCB"
  stage n2_transfer_s$S "n2_q00_pytest" -- uv run csr adoption run --tier $TIER \
    --arms q2_act_tgt,q5_all_tab,t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers \
    --neg-w 0.1 --seed $S --n-boot $BNB --no-strata --params "$PM"
done
# R-val seeds 23 and 42 are already inside r15_val (seeds 17 / 23 / 42): nothing to add.
echo "$(date +%T) queue 2 finished (MODE=$MODE)" | tee -a "$LOG"
touch "$D/queue2.done"
