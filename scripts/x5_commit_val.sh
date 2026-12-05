#!/usr/bin/env bash
# X5: commit the val report BEFORE any test origin is read (prereg a1_x5_payments.md section 9). Called by scripts/queue_x5.sh after the val report stage.
# Local commit only, then one best-effort plain push (never forced, never preceded by a pull: a rejected push is only noted). Exit 1 if the report is missing.
cd "$(dirname "$0")/.." || exit 1
R=docs/results/x5_val_report.md
[[ -s $R ]] || { echo "x5_commit_val: $R missing or empty" >&2; exit 1; }
sha256sum "$R" | cut -d' ' -f1 > artifacts/x5/val_report.sha256
for i in 1 2 3 4 5; do   # another agent may hold the index lock for a moment
  if git add "$R" && git commit -q -m "docs(results): X5 val report (committed by the queue before any test read)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$R"; then ok=1; break; fi
  sleep 20
done
[[ -n ${ok:-} ]] || { echo "x5_commit_val: git commit failed" >&2; exit 1; }
git log -1 --format='x5_commit_val: committed %h' 
git push -q origin "$(git branch --show-current)" 2>&1 || echo "x5_commit_val: push not done (rejected or offline); the local commit exists and is what the test guard checks"
exit 0
