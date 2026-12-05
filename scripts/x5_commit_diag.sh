#!/usr/bin/env bash
# X5 amendment 1: commit the leakage-diagnostic report BEFORE any feature is built (docs/prereg/a1_x5_amendment_1.md section 4). Called by scripts/queue_x5.sh after the decide stage.
# Local commit only, then one best-effort plain push (never forced, never preceded by a pull: a rejected push is only noted). Also commits the amendment file if the fallback appended a Deviations entry.
# Exit 1 if the report is missing.
cd "$(dirname "$0")/.." || exit 1
R=docs/results/x5_leak_diagnostic.md
A=docs/prereg/a1_x5_amendment_1.md
[[ -s $R ]] || { echo "x5_commit_diag: $R missing or empty" >&2; exit 1; }
[[ -s artifacts/x5/primary_block.txt ]] || { echo "x5_commit_diag: artifacts/x5/primary_block.txt missing" >&2; exit 1; }
sha256sum "$R" | cut -d' ' -f1 > artifacts/x5/leak_diagnostic_report.sha256
paths=("$R"); git diff --quiet -- "$A" || paths+=("$A")
for i in 1 2 3 4 5; do   # another agent may hold the index lock for a moment
  if git add -- "${paths[@]}" && git commit -q -m "docs(results): X5 leakage diagnostic and primary-block decision: $(cat artifacts/x5/primary_block.txt) (committed by the queue before any feature build)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "${paths[@]}"; then ok=1; break; fi
  sleep 20
done
[[ -n ${ok:-} ]] || { echo "x5_commit_diag: git commit failed" >&2; exit 1; }
git log -1 --format='x5_commit_diag: committed %h'
git push -q origin "$(git branch --show-current)" 2>&1 || echo "x5_commit_diag: push not done (rejected or offline); the local commit exists and is what the guard checks"
exit 0
