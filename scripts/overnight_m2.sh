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

P=$D/tuned_params.json
until [[ -f $D/run_g48_s3b.done ]]; do sleep 20; done

# 0. tests (a red test stops the whole queue: hard failure)
stage q00_pytest "" -- uv run pytest -q -x
[[ -f $D/q00_pytest.done ]] || { echo "tests red: queue stopped" | tee -a $D/queue.log; exit 2; }

# 1-3, 6. calibration, aggregation, diagnostics, M2b report
stage q01_m2b_report "q00_pytest" -- uv run csr adoption m2b-report --tests "$(tail -1 $D/q00_pytest.log)"

# 7. LR (C from a 5-value grid on inner-val)
stage q07_lr "q00_pytest" -- uv run csr adoption run --model lr --tier S3 --arms q2_act_tgt,q5_all_tab --neg-w 0.1 --seed 17 --n-boot 50

# 8. transfer matrix: tuning parity (Optuna 50 trials per arm), then S3 seed 17 with 1,000 replicates
[[ -f $D/tuned_params_m2c.json ]] || cp $P $D/tuned_params_m2c.json
stage q08a_transfer_tune "q00_pytest" -- uv run csr adoption tune --out $D/tuned_params_m2c.json \
  --arms t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers
stage q08b_transfer_run "q08a_transfer_tune" -- uv run csr adoption run --tier S3 \
  --arms q2_act_tgt,q5_all_tab,t_add_retail,t_add_marketplace,t_add_offers,t_loo_retail,t_loo_marketplace,t_loo_offers \
  --neg-w 0.1 --seed 17 --n-boot 1000 --no-strata --params $D/tuned_params_m2c.json

# 9. CatBoost, protocol A1, 3 h for the whole tuning stage (n_trials derived once, equal for all studies)
stage q09a_cb_tune "q00_pytest" -- uv run csr adoption tune --model catboost --budget-min 170 --arms q2_act_tgt,q5_all_tab --out $D/tuned_params_cb.json
stage q09b_cb_run "q09a_cb_tune" -- uv run csr adoption run --model catboost --tier S3 --arms q2_act_tgt,q5_all_tab --neg-w 0.1 --seed 17 --n-boot 50 --params $D/tuned_params_cb.json

# 10. M2c report
stage q10_m2c_report "q07_lr" -- uv run csr adoption m2c-report
echo "$(date +%T) queue 1 finished" | tee -a $D/queue.log
touch $D/queue1.done
