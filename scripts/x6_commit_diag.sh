#!/usr/bin/env bash
# X6 section 7.1: commit the receipts leakage-diagnostic report BEFORE any receipts feature is built. Called by scripts/queue_x6.sh after the decide stage.
# Local commit only, then one best-effort plain push (never forced, never preceded by a pull: a rejected push is only noted). Also commits the prereg file if the fallback appended a Deviations entry.
# Exit 1 if the report is missing.
cd "$(dirname "$0")/.." || exit 1
R=docs/results/x6_leak_diagnostic.md
A=docs/prereg/a1_x6_signal_ext.md
[[ -s $R ]] || { echo "x6_commit_diag: $R missing or empty" >&2; exit 1; }
[[ -s artifacts/x6/primary_receipts_block.txt ]] || { echo "x6_commit_diag: artifacts/x6/primary_receipts_block.txt missing" >&2; exit 1; }
sha256sum "$R" | cut -d' ' -f1 > artifacts/x6/leak_diagnostic_report.sha256
paths=("$R"); git diff --quiet -- "$A" || paths+=("$A")
for i in 1 2 3 4 5; do   # another agent may hold the index lock for a moment
  if git add -- "${paths[@]}" && git commit -q -m "docs(results): X6 receipts leakage diagnostic and primary receipts block: $(cat artifacts/x6/primary_receipts_block.txt) (committed by the queue before any receipts feature build)" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" -- "${paths[@]}"; then ok=1; break; fi
  sleep 20
done
[[ -n ${ok:-} ]] || { echo "x6_commit_diag: git commit failed" >&2; exit 1; }
git log -1 --format='x6_commit_diag: committed %h'
GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin "$(git branch --show-current)" 2>&1 || echo "x6_commit_diag: push not done (rejected or offline); the local commit exists and is what the guard checks"
exit 0
