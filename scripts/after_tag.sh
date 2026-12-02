#!/usr/bin/env bash
# Run after `git tag a1-prereg <commit>` (the user tags). Starts the CPU chain and the Track M test on the GPU side; a failure in one never stops the other.
#   CPU (run_guarded 26 GB, log queue_cpu.log): S2 test samples/features (Track M inputs) -> core test stream -> E1.7 test -> X2 test
#   GPU (10 GB, log queue_gpu.log): Track M on the test, descriptive (waits for the S2 test features); the X1 stream on val keeps running on its own.
cd "$(dirname "$0")/.." || exit 1
git tag --list a1-prereg | grep -q a1-prereg || { echo "tag a1-prereg missing"; exit 2; }
( bash scripts/e17_cpu.sh test prep; bash scripts/test_stream_cpu.sh; bash scripts/e17_cpu.sh test; bash scripts/x2_cpu.sh test ) > artifacts/m2b/after_tag_cpu.stdout 2>&1 &
( bash scripts/trackm_test_gpu.sh ) > artifacts/m2b/after_tag_gpu.stdout 2>&1 &
wait
