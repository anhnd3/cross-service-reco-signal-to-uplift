#!/usr/bin/env bash
# One sequential queue (plan 23.2): q00_pytest -> q07_lr -> r11..r15 (replication) -> q08a/b (transfer) -> q09a/b (CatBoost <= 3 h)
# -> q01_m2b_report -> q10_m2c_report. One job at a time, each through run_guarded (28 GB) and /usr/bin/time -v.
# Per stage: <D>/<stage>.{log,time,done|failed} and one line in <D>/queue.log. A failed stage (after one retry) skips only its dependents.
# Hard failures stop the queue: red tests at q00. (An RSS kill, exit 137, is not retried and is recorded as failed.)
#
#   MODE=real  bash scripts/overnight_all.sh      # the night run (S3, 50 trials, 1,000 replicates, CatBoost 170 min)
#   MODE=smoke bash scripts/overnight_all.sh      # preflight: S1, 2 trials, 20 replicates, CatBoost 3 min, replication on uhash < 5;
#                                                 # everything is written under artifacts/smoke (CSR_SMOKE), the real artifacts are untouched
cd "$(dirname "$0")/.." || exit 1
MODE=${MODE:-real}

if [[ $MODE == smoke ]]; then
  export CSR_SMOKE=$PWD/artifacts/smoke
  D=$CSR_SMOKE/artifacts/m2b
  TIER=S1; TUNE_TIER=S1; VAL_TIER=S1; WTIER=S1
  NT=2; NB_BIG=20; NB_SMALL=20; CB_BUDGET=3; UH=5; RNT=2; RNB=20
else
  D=artifacts/m2b
  TIER=S3; TUNE_TIER=S2; VAL_TIER=S3; WTIER=S2
  NT=50; NB_BIG=1000; NB_SMALL=50; CB_BUDGET=170; UH=100; RNT=50; RNB=1000
fi
mkdir -p "$D"
P=$D/tuned_params.json
PM=$D/tuned_params_m2c.json
PCB=$D/tuned_params_cb.json
TUNE_T="--tune-tier $TUNE_TIER --val-tier $VAL_TIER --n-trials $NT"

# stage NAME "DEP1 DEP2" -- command...
stage() {
  local name=$1 deps=$2; shift 3
  [[ -f $D/$name.done ]] && return 0
  for d in $deps; do
    if [[ -f $D/$d.failed || ! -f $D/$d.done ]]; then
      echo "skip $name: dependency $d not done" | tee -a "$D/queue.log"; echo "dependency $d" > "$D/$name.failed"; return 0
    fi
  done
  rm -f "$D/$name.failed"
  local rc
  for attempt in 1 2; do
    echo "$(date +%T) start $name (attempt $attempt)" | tee -a "$D/queue.log"
    /usr/bin/time -v -o "$D/$name.time" python3 scripts/run_guarded.py --limit-gb 28 -- "$@" > "$D/$name.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 ]]; then touch "$D/$name.done"; echo "$(date +%T) done $name" | tee -a "$D/queue.log"; return 0; fi
    echo "$(date +%T) $name exit $rc" | tee -a "$D/queue.log"
    [[ $rc -eq 137 ]] && break   # RSS guard fired: a retry would fail the same way
  done
  echo "exit $rc, see $D/$name.log: $(grep -E '^[A-Za-z]*(Error|Exception)|Error:' "$D/$name.log" | tail -1)" > "$D/$name.failed"
}

# ---- 0. tests (red = hard failure). In smoke the suite was just run by hand, so the stage only marks it.
if [[ $MODE == smoke ]]; then touch "$D/q00_pytest.done"; echo "(smoke: tests not repeated)" > "$D/q00_pytest.log"
else
  stage q00_pytest "" -- uv run pytest -q -x
  [[ -f $D/q00_pytest.done ]] || { echo "tests red: queue stopped" | tee -a "$D/queue.log"; exit 2; }
fi
TESTS=$(grep -E "[0-9]+ passed" "$D/q00_pytest.log" 2>/dev/null | tail -1)

# ---- smoke only: the artifacts the real night already has (tuned q2/q5 parameters, S1 ladder runs for the report)
if [[ $MODE == smoke ]]; then
  stage s_base_tune "" -- uv run csr adoption tune $TUNE_T --arms q2_act_tgt,q5_all_tab --out "$P"
  A=q1_act,q2_act_tgt,q3_act_tgt_ntv,q4_act_tgt_srcvol,q5_all_tab,q6_all_tab_trans
  stage s_lgbm_s17 "s_base_tune" -- uv run csr adoption run --tier $TIER --arms $A --neg-w 0.1 --seed 17 --n-boot $NB_BIG --params "$P"
  stage s_lgbm_s23 "s_base_tune" -- uv run csr adoption run --tier $TIER --arms q2_act_tgt,q5_all_tab --neg-w 0.1 --seed 23 --n-boot $NB_SMALL --params "$P"
  stage s_lgbm_w1 "s_base_tune" -- uv run csr adoption run --tier $TIER --arms q2_act_tgt,q5_all_tab --neg-w 1.0 --seed 17 --n-boot $NB_SMALL --params "$P"
fi

# ---- 1. LR (C from a 5-value grid on inner-val)
stage q07_lr "q00_pytest" -- uv run csr adoption run --model lr --tier $TIER --arms q2_act_tgt,q5_all_tab --neg-w 0.1 --seed 17 --n-boot $NB_SMALL

# ---- 2. replication Zvuk -> MegaMarket, val only (plan 22.3). Gate G-R failing (exit 3) skips r14d/r15: fall back to MBD-mini.
stage r11_manifest "q00_pytest" -- uv run csr replication manifest
stage r14a_interim "q00_pytest" -- uv run csr replication interim --uhash-lt $UH
stage r14b_index "r14a_interim" -- uv run csr replication index
stage r14c_samples "r14b_index" -- uv run csr replication samples --split train,val
if [[ $MODE == smoke ]]; then   # 5% of users cannot reach G-R; the smoke still has to run features and R-val
  stage r13_probe "r14c_samples" -- bash -c 'uv run csr replication probe; rc=$?; [[ $rc -eq 3 ]] && exit 0; exit $rc'
else
  stage r13_probe "r14c_samples" -- uv run csr replication probe
fi
stage r14d_features "r13_probe" -- uv run csr replication features --split train,val
stage r15_val "r14d_features" -- uv run csr replication run --n-trials $RNT --n-boot $RNB

# ---- 3. transfer matrix (tuning parity for every arm, then S3 seed 17 with 1,000 replicates)
[[ -f $PM ]] || cp "$P" "$PM"
stage q08a_transfer_tune "q00_pytest" -- uv run csr adoption tune $TUNE_T --out "$PM" \
  --arms t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers
stage q08b_transfer_run "q08a_transfer_tune" -- uv run csr adoption run --tier $TIER \
  --arms q2_act_tgt,q5_all_tab,t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers \
  --neg-w 0.1 --seed 17 --n-boot $NB_BIG --no-strata --params "$PM"

# ---- 4. CatBoost, protocol A1: one wall budget for the whole tuning stage, n_trials derived once and equal for all studies
stage q09a_cb_tune "q00_pytest" -- uv run csr adoption tune --model catboost --budget-min $CB_BUDGET --tune-tier $TUNE_TIER --val-tier $VAL_TIER \
  --arms q2_act_tgt,q5_all_tab --out "$PCB"
stage q09b_cb_run "q09a_cb_tune" -- uv run csr adoption run --model catboost --tier $TIER --arms q2_act_tgt,q5_all_tab --neg-w 0.1 --seed 17 --n-boot $NB_SMALL --params "$PCB"

# ---- 5. reports last: they only read artifacts, so a bug here is fixed in the morning without recomputing anything
stage q01_m2b_report "q00_pytest" -- uv run csr adoption m2b-report --tests "$TESTS" --tier $TIER --w-tier $WTIER
stage q10_m2c_report "q07_lr" -- uv run csr adoption m2c-report --tier $TIER --n-boot $NB_BIG

echo "$(date +%T) queue finished (MODE=$MODE)" | tee -a "$D/queue.log"
touch "$D/queue.done"
