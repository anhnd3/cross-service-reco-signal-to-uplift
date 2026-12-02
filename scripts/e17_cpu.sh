#!/usr/bin/env bash
# E1.7 sensitivities, CPU. Usage: scripts/e17_cpu.sh val   (dry run on val, no tag needed; builds the train/val samples and features of every calendar)
#                                scripts/e17_cpu.sh test  (after the tag: test samples and features of every calendar, the runs on the test, refit with val on S3)
# Calendars main_v1, B30, B90, W90, H28, g48 (tier S2, tuned parameters of the main calendar), the main calendar on S2 as comparator, E-retro read from each run.
# Log: artifacts/m2b/queue_cpu.log (same file as the core test stream, run after it); run_guarded 26 GB.
cd "$(dirname "$0")/.." || exit 1
SPLIT=${1:-val}
D=artifacts/m2b
LOG=$D/queue_cpu.log
LIM=26
P=$D/tuned_params.json
echo "$(date +%T) e17 $SPLIT start" | tee -a "$LOG"
if [[ $SPLIT == test ]]; then
  git tag --list a1-prereg | grep -q a1-prereg || { echo "tag a1-prereg missing: e17 test not starting" | tee -a "$LOG"; exit 2; }
  sha256sum -c docs/prereg/locked_artifacts.sha256 > "$D/e17_locked_artifacts.log" 2>&1 || { echo "locked artifact hash mismatch: e17 test not starting" | tee -a "$LOG"; exit 2; }
fi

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
    /usr/bin/time -v -o "$D/$name.time" python3 scripts/run_guarded.py --limit-gb $LIM -- "$@" > "$D/$name.log" 2>&1
    rc=$?
    if [[ $rc -eq 0 ]]; then touch "$D/$name.done"; echo "$(date +%T) done $name" | tee -a "$LOG"; return 0; fi
    echo "$(date +%T) $name exit $rc" | tee -a "$LOG"
    [[ $rc -eq 137 ]] && break
  done
  echo "exit $rc, see $D/$name.log: $(grep -E '^[A-Za-z]*(Error|Exception)|Error:' "$D/$name.log" | tail -1)" > "$D/$name.failed"
}

if [[ $SPLIT == test ]]; then SPL="--split test --scope full"; else SPL="--split train,val"; fi
RUNARGS="--tier S2 --outcomes A1,B1,B2 --arms q2_act_tgt,q5_all_tab --split $SPLIT --neg-w 0.1 --seed 17 --n-boot 1000 --params $P"
DEP=""; [[ $SPLIT == test ]] && DEP="t01_index_full"

# `scripts/e17_cpu.sh test prep` stops after the S2 test samples and features of the main calendar (what Track M on the test needs); the full index is built here
# under the same stage marker as in test_stream_cpu.sh, which then skips it.
[[ $SPLIT == test ]] && stage t01_index_full "" -- uv run csr adoption index --scope full
# main calendar on S2 (comparator; on the test it also builds the S2 test samples and features that Track M on the test needs)
stage e17_${SPLIT}_main_samples "$DEP" -- uv run csr adoption samples --tier S2 $SPL
stage e17_${SPLIT}_main_features "e17_${SPLIT}_main_samples" -- uv run csr adoption features --tier S2 $SPL
[[ ${2:-} == prep ]] && { echo "$(date +%T) e17 prep end" | tee -a "$LOG"; exit 0; }
stage e17_${SPLIT}_main_run "e17_${SPLIT}_main_features" -- uv run csr adoption run $RUNARGS
for C in main_v1 B30 B90 W90 H28 g48; do
  CFG=configs/experiments/a1/e1_7_$C.yaml; [[ $C == g48 ]] && CFG=configs/experiments/a1/e1_1_ladder_g48.yaml
  stage e17_${SPLIT}_${C}_samples "$DEP" -- env CSR_A1_CONFIG=$PWD/$CFG uv run csr adoption samples --tier S2 $SPL
  stage e17_${SPLIT}_${C}_features "e17_${SPLIT}_${C}_samples" -- env CSR_A1_CONFIG=$PWD/$CFG uv run csr adoption features --tier S2 $SPL
  stage e17_${SPLIT}_${C}_run "e17_${SPLIT}_${C}_features" -- env CSR_A1_CONFIG=$PWD/$CFG uv run csr adoption run $RUNARGS
done
if [[ $SPLIT == test ]]; then   # refit with the val origins (same parameters and rounds), main calendar, tier S3 like the headline
  stage e17_test_refitval_s3 "t03_features_test" -- uv run csr adoption run --tier S3 --outcomes A1,B1,B2 --arms q2_act_tgt,q5_all_tab --split test --neg-w 0.1 --seed 17 \
    --n-boot 1000 --params $P --refit-val
fi
stage e17_${SPLIT}_report "" -- uv run csr adoption e17-report --split $SPLIT --report docs/results/e17_${SPLIT}_report.md
echo "$(date +%T) e17 $SPLIT end" | tee -a "$LOG"
