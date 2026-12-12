#!/usr/bin/env bash
# X6: commit the val report BEFORE any test origin is read (prereg a1_x6_signal_ext.md section 14). Called by scripts/queue_x6.sh after the val report stage.
# Local commit only, then one best-effort plain push (never forced, never preceded by a pull: a rejected push is only noted). Exit 1 if the report is missing.
cd "$(dirname "$0")/.." || exit 1
R=docs/results/x6_val_report.md
[[ -s $R ]] || { echo "x6_commit_val: $R missing or empty" >&2; exit 1; }
sha256sum "$R" | cut -d' ' -f1 > artifacts/x6/val_report.sha256
for i in 1 2 3 4 5; do   # another agent may hold the index lock for a moment
  if git add "$R" && git commit -q -m "docs(results): X6 val report (committed by the queue before any test read)" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" -- "$R"; then ok=1; break; fi
  sleep 20
done
[[ -n ${ok:-} ]] || { echo "x6_commit_val: git commit failed" >&2; exit 1; }
git log -1 --format='x6_commit_val: committed %h'
GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin "$(git branch --show-current)" 2>&1 || echo "x6_commit_val: push not done (rejected or offline); the local commit exists and is what the test guard checks"
exit 0
