"""X2 report (descriptive): where the gain of Q5 over Q2 comes from. Reads the JSON of ``adoption x2``; nothing is recomputed."""

from __future__ import annotations


def _p(x: float, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%"


def render(res: dict[str, dict], split: str) -> str:
    title = "locked test" if split == "test" else "val"
    L = [f"# X2 on the {title}: where the gain of Q5 comes from (descriptive)\n",
         "Q5 is retrained identically to the ladder (tier S2, tuned parameters, CPU) and scored on a fixed 25% of the users of tier S3 (`user_id % 4 == 0`). These analyses explain the model and "
         "not behaviour. The Q5 features hold no category of the source items, so a *family* is surface x action of the source events (marketplace/offers); categories would need a new "
         "event-derived block and are not part of this report. LightGBM has no SHAP interaction values: the naive vs non-naive contrast of the mean source SHAP stands in for the interaction.\n"]
    for oid, r in res.items():
        L += [f"## {oid}: {r['rows']:,} rows, {r['positives']:,} positives, {r['rounds']} rounds\n", "### Grouped permutation importance (relative AP change when the group is shuffled; 95% CI, paired user-cluster bootstrap)\n",
              "| group | all | naive | aware | highintent |", "| --- | --- | --- | --- | --- |"]
        pi = r["perm_importance"]
        order = sorted(pi["all"], key=lambda k: pi["all"][k]["r"])
        for k in order[:25]:
            L.append(f"| {k} | " + " | ".join(f"{_p(pi[m][k]['r'])} [{_p(pi[m][k]['r_lo'])}, {_p(pi[m][k]['r_hi'])}]" for m in ("all", "naive", "aware", "highintent")) + " |")
        if len(order) > 25:
            L.append(f"| ... {len(order) - 25} more groups in the JSON | | | | |")
        sh = r["shap"]
        L += ["", "### TreeSHAP by group (mean |sum of the SHAP values of the group| per row, log-odds)\n", "| group | all | naive | aware | highintent |", "| --- | --- | --- | --- | --- |"]
        for k in sh["groups"]["all"]:
            L.append(f"| {k} | " + " | ".join(f"{sh['groups'][m][k]['mean_abs']:.4f}" for m in ("all", "naive", "aware", "highintent")) + " |")
        d = sh["source_shap_naive_minus_nonnaive"]
        L += ["", f"Mean source SHAP, naive minus non-naive: {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] ({d['note']}).\n", "Top families by mean |SHAP| among naive users:\n",
              "| family | mean |SHAP| naive | mean SHAP naive |", "| --- | --- | --- |"]
        for k, v in sorted(sh["families"]["naive"].items(), key=lambda kv: -kv[1]["mean_abs"])[:12]:
            L.append(f"| {k} | {v['mean_abs']:.4f} | {v['mean']:+.4f} |")
        L += ["", "### Bridge table (model-free): naive users who touched the family in the last 60 days vs not\n", "| family | touched n | not touched n | rate touched | rate not | lift [95% CI] | mean |SHAP| naive |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for b in r["bridge"][:15]:
            L.append(f"| {b['family']} | {b['n1']:,} | {b['n0']:,} | {b['rate1']:.4f} | {b['rate0']:.4f} | {b['lift']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}] | {b['shap_mean_abs_naive']:.4f} |")
        if "bridge_spearman" in r:
            s = r["bridge_spearman"]
            L.append(f"\nSpearman correlation between the lift ranking and the SHAP ranking over {s['n']} families: {s['rho']:+.2f} (p = {s['p']:.3f}).")
        ref = r.get("recency_reference")
        L += ["", "### Recency: naive users by the shortest window with a source event (reference: last source event within 60 days, i.e. 30 to 60 days before the origin)\n",
              "| last source event within | n | rate | rate of the reference | lift vs reference [95% CI] |", "| --- | --- | --- | --- | --- |"]
        if ref:
            L.append(f"| {ref['last_source_event_within_days']} d (reference) | {ref['n']:,} | {ref['rate']:.4f} | {ref['rate']:.4f} | 1.00 |")
        for b in r["recency"]:
            L.append(f"| {b['last_source_event_within_days']} d | {b['n1']:,} | {b['rate1']:.4f} | {b['rate0']:.4f} | {b['lift']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}] |")
        if ref:
            L.append(f"\nNaive users with no source event in 60 days: {ref['n_no_source_event_60d']:,} users, {ref['pos_no_source_event_60d']} adopters (not used as a reference: a lift against zero adopters is undefined).")
        if r.get("rerank"):
            L += ["", "### Re-ranking: users in the top p% by Q5 and not by Q2 (moved in) vs in the top by Q2 and not by Q5 (moved out), tier S3\n",
                  "| top | cohort | overlap of the two top sets | moved in n | rate moved in | moved out n | rate moved out | ratio [95% CI] |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for b in r["rerank"]:
                L.append(f"| {b['top']:.0%} | {b['cohort']} | {b['overlap']:.2f} | {b['moved_in_n']:,} | {b['rate1']:.4f} | {b['moved_out_n']:,} | {b['rate0']:.4f} | {b['lift']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}] |")
        L.append("")
    return "\n".join(L) + "\n"
