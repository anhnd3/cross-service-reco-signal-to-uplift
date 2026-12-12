#!/usr/bin/env bash
# X6: commit the E0a audit report (docs/prereg/a1_x6_signal_ext.md section 5) before any X6 model stage. Called by scripts/queue_x6.sh after the e0a stage.
# Local commit only, then one best-effort plain push (never forced, never preceded by a pull: a rejected push is only noted). Exit 1 if the report is missing.
cd "$(dirname "$0")/.." || exit 1
R=docs/results/x6_e0a_audit.md
[[ -s $R ]] || { echo "x6_commit_e0a: $R missing or empty" >&2; exit 1; }
for i in 1 2 3 4 5; do   # another agent may hold the index lock for a moment
  if git add -- "$R" && git commit -q -m "docs(results): X6 E0a label and cohort audit (committed by the queue before any X6 model)" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" -- "$R"; then ok=1; break; fi
  sleep 20
done
[[ -n ${ok:-} ]] || { echo "x6_commit_e0a: git commit failed" >&2; exit 1; }
git log -1 --format='x6_commit_e0a: committed %h'
GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin "$(git branch --show-current)" 2>&1 || echo "x6_commit_e0a: push not done (rejected or offline); the local commit exists"
exit 0
