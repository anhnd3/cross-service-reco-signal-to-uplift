"""Animated explanatory figures of Article 1 (Signal): inline SVG / HTML, CSS animation and a little vanilla JS.

No external script, font or image is used. Every figure shows its complete, explanatory state at rest, and every
animation stops under `prefers-reduced-motion: reduce` (the JS also checks the media query).

Numbers drawn in the figures:
  * results (confidence intervals, p values, AP) come from `make_figures.py` (TRANSFER, VAL_STEPS) or from the
    `X1_*` tables below; `tests/regression/test_a1_article.py` re-reads the reports and checks each one;
  * design numbers (origins, windows, horizon, embargo) are checked against the registration text by `LITERALS`;
  * users, tokens and the dots of the bootstrap figure are illustrative and are labelled as such in the captions.

`build_html.py` imports FIGURES, CSS and JS from here.
"""

from __future__ import annotations

import html
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_make_figures():
    if "make_figures" in sys.modules:
        return sys.modules["make_figures"]
    spec = importlib.util.spec_from_file_location("make_figures", HERE / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_figures"] = mod
    spec.loader.exec_module(mod)
    return mod


FIG = _load_make_figures()
C = FIG.C

X1T = "docs/results/x1_test_report.md"
# X1, locked test (x1_test_report.md, table "LightGBM Q2 -> Q5 | SASRec target only -> all domains | ... | shuffled -> ordered")
X1_ALL_DOMAIN = {
    "A1": C(34.7, 25.5, 41.8, X1T, "| A1 | +10.5% [+6.5%, +15.0%] | +34.7%"),
    "B1": C(16.2, 13.3, 19.1, X1T, "| B1 | +2.6% [+1.1%, +3.9%] | +16.2%"),
    "B2": C(11.8, 10.2, 13.5, X1T, "| B2 | +2.0% [+1.2%, +2.8%] | +11.8%"),
}
X1_SHUFFLE = {
    "A1": C(-1.7, -6.0, 2.5, X1T, "| A1 | +10.5% [+6.5%, +15.0%] |"),
    "B1": C(3.6, 2.1, 5.4, X1T, "| B1 | +2.6% [+1.1%, +3.9%] |"),
    "B2": C(1.2, 0.3, 2.2, X1T, "| B2 | +2.0% [+1.2%, +2.8%] |"),
}

# Design numbers drawn in the calendar and landmarking figures: (source file, text that must be in it)
LITERALS = [
    ("docs/prereg/a1_signal.md", "train 1150 to 1220"),
    ("docs/prereg/a1_signal.md", "inner-val {1213, 1220}"),
    ("docs/prereg/a1_signal.md", "val {1235, 1242, 1249}"),
    ("docs/prereg/a1_signal.md", "gap {1256}"),
    ("docs/results/a1_v1.0.md", "test 1264 to 1292 (five origins)"),
    ("docs/results/a1_v1.0.md", "horizon H = 14 days, history window W = 60 days"),
    ("docs/results/a1_v1.0.md", "embargo g = 12 h, origins every 7 days"),
    ("docs/protocol/a1_protocol.md", "1196"),
    ("docs/protocol/a1_protocol.md", "1208"),
    ("docs/results/tecd_full_probe.md", "days 1082 to 1308"),
]


def all_estimates() -> list[dict]:
    est: list[dict] = []
    for table in (X1_ALL_DOMAIN, X1_SHUFFLE):
        est.extend(table.values())
    return est


def _fmt(e: dict) -> str:
    return f"{e['r']:+.1f}% [{e['lo']:+.1f}%, {e['hi']:+.1f}%]"


# --------------------------------------------------------------------------------------------------------------
# Calendar (design) constants
# --------------------------------------------------------------------------------------------------------------
TRAIN = [1150, 1157, 1164, 1171, 1178, 1185, 1192, 1199, 1206, 1213, 1220]
INNER_VAL = [1213, 1220]
VAL = [1235, 1242, 1249]
GAP = [1256]
TEST = [1264, 1271, 1278, 1285, 1292]
DAY0, DAY1 = 1082, 1308
DRIFT = (1196, 1208)


def _e(s: str) -> str:
    return html.escape(s, quote=True)


# --------------------------------------------------------------------------------------------------------------
# Figure 01: abstraction ladder (HTML/CSS)
# --------------------------------------------------------------------------------------------------------------
def ladder() -> str:
    rungs = [
        ("SKU or offer", "One dated flight, one plan, one screening.", 4, 1, False),
        ("Entity", "A route, a film, a merchant. Needs a mapping table to standardise.", 3, 2, False),
        ("Category", "Japanese food, action films, coach tickets. Depends on a taxonomy.", 2, 3, False),
        ("Service", "Flight booking, retail shopping, paying a bill. Always stable, always owned by the platform.", 1, 4, True),
    ]
    cards = []
    for i, (name, text, detail, stab, here) in enumerate(rungs):
        meter = lambda n, label: (  # noqa: E731
            f'<div class="a-meter-row"><span>{label}</span><span class="a-meter" aria-hidden="true">'
            + "".join(f'<i class="{"on" if k < n else ""}"></i>' for k in range(4))
            + "</span></div>"
        )
        badge = '<span class="a-badge">This series scores here</span>' if here else ""
        cards.append(
            f'<div class="a-rung{" is-here" if here else ""}" style="--i:{i}">'
            f'<span class="a-tag">{_e(name)}</span><p>{_e(text)}</p>'
            f'{meter(detail, "detail")}{meter(stab, "stability")}{badge}</div>'
        )
    return (
        '<div class="a-fig a-ladder-fig" role="group" aria-label="Abstraction ladder: SKU or offer, entity, category, '
        'service. Detail falls and stability rises from left to right; the series scores at the service rung.">'
        f'<div class="a-ladder">{"".join(cards)}</div>'
        '<div class="a-axis" aria-hidden="true"><span>more detail, less stable</span>'
        '<span class="a-axis-line"></span><span>less detail, more stable</span></div></div>'
    )


# --------------------------------------------------------------------------------------------------------------
# Figure 02: landmarking (JS builds the SVG)
# --------------------------------------------------------------------------------------------------------------
def landmark() -> str:
    return (
        '<div class="a-fig a-js" data-anim="landmark">'
        '<div class="fig-scroll" tabindex="0" role="region" aria-label="Landmarking animation (scrolls sideways on narrow screens)">'
        '<div class="a-svg a-wide" role="img" aria-label="An origin slides week by week along the day axis. For each origin the '
        'figure shows a 60-day history window, a 12-hour embargo and a 14-day outcome window, and what happens to five '
        'illustrative users: still at risk, left the risk set, inside the embargo, or adopting inside the window."></div></div>'
        '<div class="a-controls"><button type="button" class="a-btn" aria-pressed="true">Pause</button>'
        '<label class="a-range"><span>Origin</span><input type="range" min="0" max="19" step="1" value="12" '
        'aria-label="Choose an origin"></label><output class="a-out" aria-live="off"></output></div>'
        '<div class="a-legend" aria-hidden="true"><span><i class="k-hist"></i>history window</span>'
        '<span><i class="k-emb"></i>12 h embargo (drawn wider than scale)</span><span><i class="k-out"></i>14-day outcome window</span>'
        '<span><i class="k-ghost"></i>previous origin\'s outcome window</span></div></div>'
    )


# --------------------------------------------------------------------------------------------------------------
# Figure 03: paired user-cluster bootstrap (JS builds the SVG)
# --------------------------------------------------------------------------------------------------------------
def bootstrap() -> str:
    a1 = FIG.TEST_PRIMARY["A1"]
    return (
        f'<div class="a-fig a-js" data-anim="bootstrap" data-r="{a1["r"]}" data-lo="{a1["lo"]}" data-hi="{a1["hi"]}">'
        '<div class="fig-scroll" tabindex="0" role="region" aria-label="Bootstrap animation (scrolls sideways on narrow screens)">'
        '<div class="a-svg a-wide a-bs" role="img" aria-label="Users are resampled with replacement 1,000 times; each resample '
        'scores both models and records r. The histogram of r fills in and its 2.5th and 97.5th percentiles give the 95% '
        f'interval, {a1["lo"]:+.1f}% to {a1["hi"]:+.1f}% around {a1["r"]:+.1f}% for A1 on the locked test."></div></div>'
        '<div class="a-controls"><button type="button" class="a-btn">Replay</button></div></div>'
    )


# --------------------------------------------------------------------------------------------------------------
# Figure 04: split calendar to scale (SVG, CSS animation)
# --------------------------------------------------------------------------------------------------------------
def calendar() -> str:
    W, H, L, R = 760, 196, 16, 744

    def X(d: float) -> float:
        return L + (d - DAY0) * (R - L) / (DAY1 - DAY0)

    out: list[str] = []
    add = out.append
    # drift band behind everything
    add(f'<rect class="k-drift" x="{X(DRIFT[0]):.1f}" y="24" width="{X(DRIFT[1]) - X(DRIFT[0]):.1f}" height="132"/>')
    add(f'<text class="t-note" x="{X((DRIFT[0] + DRIFT[1]) / 2):.1f}" y="16" text-anchor="middle">level shift of retail views, days {DRIFT[0]} to {DRIFT[1]}</text>')
    # span bars
    y0 = 34
    add(f'<rect class="k-hb" x="{X(DAY0):.1f}" y="{y0}" width="{X(TRAIN[0]) - X(DAY0):.1f}" height="14"/>')
    add(f'<text class="t-note" x="{X(DAY0) + 4:.1f}" y="{y0 + 11}">history + burn-in, first origin</text>')
    spans = [("train", TRAIN), ("val", VAL), ("gap", GAP), ("test", TEST)]
    for cls, days in spans:
        a, b = days[0], days[-1]
        if a == b:
            a, b = a - 1.5, b + 1.5
        add(f'<rect class="s-{cls} k-span" x="{X(a):.1f}" y="{y0}" width="{X(b) - X(a):.1f}" height="14"/>')
    # inner-val marks
    # origins and label windows
    k = 0
    for cls, days in spans:
        for d in days:
            row = 96 + (k % 2) * 8
            add(f'<rect class="s-{cls} a-lab" x="{X(d):.1f}" y="{row}" width="{X(d + 14) - X(d):.1f}" height="5" style="--k:{k}"/>')
            add(f'<rect class="s-{cls} a-orig" x="{X(d) - 2:.1f}" y="62" width="4" height="26" rx="1" style="--k:{k}"/>')
            k += 1
    for d in INNER_VAL:
        add(f'<rect class="k-inner" x="{X(d) - 4:.1f}" y="58" width="8" height="34" rx="2"/>')
    add(f'<text class="t-note" x="{X(1217.5):.1f}" y="52" text-anchor="middle">inner-val</text>')
    # axis
    ay = 124
    add(f'<line class="axis" x1="{L}" y1="{ay}" x2="{R}" y2="{ay}"/>')
    for d in (DAY0, 1150, 1220, 1235, 1249, 1264, 1292, DAY1):
        anchor = "start" if d == DAY0 else ("end" if d == DAY1 else "middle")
        dx = -2 if d == DAY0 else (2 if d == DAY1 else 0)
        add(f'<line class="tick" x1="{X(d):.1f}" y1="{ay - 4}" x2="{X(d):.1f}" y2="{ay + 4}"/>')
        add(f'<text x="{X(d) + dx:.1f}" y="{ay + 17}" text-anchor="{anchor}">{d}</text>')
    # span labels
    ly = 160
    labels = [("train", TRAIN, f"train, {len(TRAIN)} origins"), ("val", VAL, f"val, {len(VAL)}"), ("test", TEST, f"test, {len(TEST)} origins")]
    for cls, days, text in labels:
        add(f'<text class="lbl l-{cls}" x="{(X(days[0]) + X(days[-1])) / 2:.1f}" y="{ly}" text-anchor="middle">{text}</text>')
    add(f'<line class="lead" x1="{X(1256):.1f}" y1="{ay + 24}" x2="{X(1256):.1f}" y2="{ly + 8}"/>')
    add(f'<text class="lbl l-gap" x="{X(1256):.1f}" y="{ly + 22}" text-anchor="middle">gap origin 1256, unused here</text>')
    svg = (
        f'<svg class="a-cal" viewBox="0 0 {W} {H}" role="img" aria-label="Split calendar to scale on the day axis {DAY0} to {DAY1}: '
        f'train origins {TRAIN[0]} to {TRAIN[-1]}, validation {VAL[0]}, {VAL[1]} and {VAL[2]}, a gap origin {GAP[0]}, test '
        f'origins {TEST[0]} to {TEST[-1]}; each origin has a 14-day label window.">{"".join(out)}</svg>'
    )
    return (
        '<div class="a-fig a-play-fig" data-anim="calendar"><div class="fig-scroll" tabindex="0" role="region" '
        'aria-label="Split calendar (scrolls sideways on narrow screens)"><div class="a-wide">' + svg + "</div></div>"
        '<div class="a-legend" aria-hidden="true"><span><i class="s-train"></i>train</span><span><i class="s-val"></i>validation</span>'
        '<span><i class="s-gap"></i>gap</span><span><i class="s-test"></i>locked test</span>'
        '<span><i class="k-driftkey"></i>level shift</span><span>thin bars: each origin\'s 14-day label window</span></div></div>'
    )


# --------------------------------------------------------------------------------------------------------------
# Figure 05: information ladder (HTML/CSS grid)
# --------------------------------------------------------------------------------------------------------------
def infoladder() -> str:
    cols = [("act", "Activity"), ("tgt", "Target history"), ("vol", "Source volume"), ("sem", "Source semantics"), ("trn", "Transitions")]
    short = {"act": "Act.", "tgt": "Target", "vol": "Src vol.", "sem": "Src sem.", "trn": "Trans."}
    rows = [
        ("Q1", "overall activity", {"act": "on"}),
        ("Q2", "activity + target history", {"act": "on", "tgt": "on"}),
        ("Q3", "volume re-represented", {"act": "on", "tgt": "on", "vol": "same"}),
        ("Q4", "+ source volume per service", {"act": "on", "tgt": "on", "vol": "on"}),
        ("Q5", "+ source semantics", {"act": "on", "tgt": "on", "vol": "on", "sem": "on"}),
        ("Q6", "+ transitions", {"act": "on", "tgt": "on", "vol": "on", "sem": "on", "trn": "on"}),
    ]
    head = '<div class="g-h g-corner" aria-hidden="true" style="grid-row:1;grid-column:1">rung</div>' + "".join(
        f'<div class="g-h" aria-hidden="true" style="grid-row:1;grid-column:{j}"><span class="g-long">{n}</span><span class="g-short">{short[k]}</span></div>'
        for j, (k, n) in enumerate(cols, start=2)
    )
    cells = [head]
    cells.append(
        '<div class="g-l" style="--r:0;grid-row:2;grid-column:1"><b>Q0</b><span>heuristics, no model</span></div>'
        '<div class="g-q0" style="grid-row:2">popularity, frequency, recency, target engagement</div>'
    )
    for r, (q, desc, have) in enumerate(rows, start=1):
        prim = " prim" if q in ("Q2", "Q5") else ""
        gr = r + 2
        cells.append(f'<div class="g-l{prim}" style="--r:{r};grid-row:{gr};grid-column:1"><b>{q}</b><span>{_e(desc)}</span></div>')
        for j, (key, name) in enumerate(cols, start=2):
            state = have.get(key, "")
            cells.append(f'<div class="g-c c-{key} {state}{prim}" style="--r:{r};grid-row:{gr};grid-column:{j}" title="{_e(name)}"></div>')
    # bracket spans the rows Q2..Q5: grid rows (header=1, Q0=2, Q1=3, Q2=4 ... Q5=7)
    cells.append('<div class="g-br"><span>primary contrast Q2 to Q5</span></div>')
    legend = "".join(
        f'<span><i class="c-{k} on"></i>{n}</span>' for k, n in cols
    ) + '<span><i class="c-vol same"></i>same information, new form</span>'
    return (
        '<div class="a-fig a-info" role="img" aria-label="Information ladder. Q1 has overall activity; Q2 adds target-service '
        'history; Q3 re-represents volume without new information; Q4 adds source volume per service; Q5 adds source '
        'semantics; Q6 adds transitions. The primary contrast is Q2 against Q5." >'
        f'<div class="a-grid">{"".join(cells)}</div><div class="a-legend" aria-hidden="true">{legend}</div></div>'
    )


# --------------------------------------------------------------------------------------------------------------
# Figure 08: where the signal comes from (SVG, CSS animation)
# --------------------------------------------------------------------------------------------------------------
def sources() -> str:
    T = FIG.TRANSFER
    S = FIG.VAL_STEPS["A1"]
    rowsA = [
        ("add offers", T[("add", "offers", "A1")], "offers", False),
        ("leave offers out", T[("loo", "offers", "A1")], "offers", False),
        ("add marketplace", T[("add", "marketplace", "A1")], "market", True),
        ("leave marketplace out", T[("loo", "marketplace", "A1")], "market", True),
    ]
    rowsB = [
        ("Q2 to Q3, volume re-represented", S[0], "grey", False),
        ("Q3 to Q4, volume split by source", S[1], "grey", False),
        ("Q4 to Q5, source semantics", S[2], "sem", False),
        ("Q5 to Q6, transitions", S[3], "grey", False),
    ]
    W, H = 780, 372
    XL, XR = 196, 612  # plot area; value range -10..+13
    VMIN, VMAX = -10.0, 13.0

    def X(v: float) -> float:
        return XL + (v - VMIN) * (XR - XL) / (VMAX - VMIN)

    out: list[str] = []
    add = out.append
    add('<defs><pattern id="a-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<rect width="6" height="6" class="hatch-bg"/><line x1="0" y1="0" x2="0" y2="6" class="hatch-ln"/></pattern></defs>')
    # MME line and zero
    add(f'<line class="mme" x1="{X(5):.1f}" y1="30" x2="{X(5):.1f}" y2="338"/>')
    add(f'<line class="zero" x1="{X(0):.1f}" y1="30" x2="{X(0):.1f}" y2="338"/>')
    add('<text class="t-head" x="16" y="20">A1 transfer, locked test (Holm p in brackets)</text>')
    add('<text class="t-head" x="16" y="190">A1 ladder steps, validation</text>')
    k = 0

    def row(y: int, label: str, est: dict, cls: str, hatched: bool, p: float | None):
        nonlocal k
        r, lo, hi = est["r"], est["lo"], est["hi"]
        x0 = X(0)
        x1 = X(r)
        left, w = (x0, x1 - x0) if r >= 0 else (x1, x0 - x1)
        origin = "left" if r >= 0 else "right"
        add(f'<text class="t-row" x="16" y="{y + 4}">{_e(label)}</text>')
        bar_cls = f"a-bar b-{cls}" + (" hatched" if hatched else "")
        add(f'<rect class="{bar_cls}" data-o="{origin}" x="{left:.1f}" y="{y - 8}" width="{w:.1f}" height="16" style="--k:{k}"/>')
        add(f'<line class="a-wh" x1="{X(lo):.1f}" y1="{y}" x2="{X(hi):.1f}" y2="{y}" style="--k:{k}"/>')
        add(f'<line class="a-wh" x1="{X(lo):.1f}" y1="{y - 5}" x2="{X(lo):.1f}" y2="{y + 5}" style="--k:{k}"/>')
        add(f'<line class="a-wh" x1="{X(hi):.1f}" y1="{y - 5}" x2="{X(hi):.1f}" y2="{y + 5}" style="--k:{k}"/>')
        pt = f" ({p:.3f})" if p is not None else ""
        add(f'<text class="t-val" x="{XR + 14}" y="{y + 4}">{r:+.1f}% [{lo:+.1f}%, {hi:+.1f}%]{pt}</text>')
        k += 1

    for i, (label, est, cls, hatched) in enumerate(rowsA):
        row(52 + i * 30, label, est, cls, hatched, est["p"])
    for i, (label, est, cls, hatched) in enumerate(rowsB):
        row(222 + i * 30, label, est, cls, hatched, None)
    # axis
    ay = 342
    add(f'<line class="axis" x1="{XL}" y1="{ay}" x2="{XR}" y2="{ay}"/>')
    for v in (-10, -5, 0, 5, 10):
        add(f'<line class="tick" x1="{X(v):.1f}" y1="{ay - 4}" x2="{X(v):.1f}" y2="{ay + 4}"/>')
        add(f'<text x="{X(v):.1f}" y="{ay + 17}" text-anchor="middle">{v:+d}%</text>'.replace("+0%", "0%"))
    add(f'<text class="t-note" x="{X(5) + 4:.1f}" y="40">MME +5%</text>')
    add(f'<text class="t-note" x="{(XL + XR) / 2:.1f}" y="{ay + 34}" text-anchor="middle">relative AP change r, 95% CI</text>')
    svg = (
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Bars with 95% confidence intervals for A1. Adding offers to Q2 gives '
        f'{T[("add","offers","A1")]["r"]:+.1f}% and leaving it out of Q5 costs {T[("loo","offers","A1")]["r"]:+.1f}%, both with Holm p 0.004. '
        f'Marketplace points the same way but with Holm p 0.076, so no direction is claimed. On validation only the semantic step '
        f'Q4 to Q5 has an interval above zero.">{"".join(out)}</svg>'
    )
    return (
        '<div class="a-fig a-play-fig" data-anim="sources"><div class="fig-scroll" tabindex="0" role="region" '
        'aria-label="Sources figure (scrolls sideways on narrow screens)"><div class="a-wide a-wide2">' + svg + "</div></div>"
        '<div class="a-legend" aria-hidden="true"><span><i class="b-offers"></i>offers</span><span><i class="b-market hatched"></i>'
        'marketplace (hatched: Holm p 0.076, no direction claimed)</span><span><i class="b-sem"></i>semantic step</span>'
        '<span><i class="b-grey"></i>other steps</span></div></div>'
    )


# --------------------------------------------------------------------------------------------------------------
# Figure 13: token streams and shuffle (JS reorders chips)
# --------------------------------------------------------------------------------------------------------------
TOKENS = ["M v", "O v", "O v", "M c", "O c", "M v", "O v", "M c", "O v", "O c", "M v", "O v"]


def tokens() -> str:
    chips = "".join(
        f'<span class="a-chip d-{t[0].lower()}" data-i="{i}"><b>{t[0]}</b>{t[2]}</span>' for i, t in enumerate(TOKENS)
    )
    a, s = X1_ALL_DOMAIN["A1"], X1_SHUFFLE["A1"]
    return (
        '<div class="a-fig a-js a-tok" data-anim="tokens">'
        '<div class="a-stream"><div class="a-slabel">Target-only stream, a user with no retail history</div>'
        '<div class="a-empty">no retail events in the window: nothing to read</div></div>'
        '<div class="a-stream"><div class="a-slabel">All-domain stream, same user <span class="a-state" aria-live="off">original order</span></div>'
        f'<div class="a-chips" role="img" aria-label="Twelve illustrative tokens from marketplace and offers, shown in original order and then shuffled.">{chips}</div></div>'
        '<div class="a-controls"><button type="button" class="a-btn" aria-pressed="false">Shuffle</button>'
        '<span class="a-hint">M marketplace, O offers; v view, c click. Illustrative tokens.</span></div>'
        '<div class="a-tiles">'
        f'<div class="a-tile"><span class="a-tv">{a["r"]:+.1f}%</span><span class="a-tl">all-domain over target-only SASRec, A1, locked test</span>'
        f'<span class="a-tn">[{a["lo"]:+.1f}%, {a["hi"]:+.1f}%]</span></div>'
        f'<div class="a-tile"><span class="a-tv">{s["r"]:+.1f}%</span><span class="a-tl">shuffled to ordered SASRec, A1, locked test: not determined</span>'
        f'<span class="a-tn">[{s["lo"]:+.1f}%, {s["hi"]:+.1f}%]</span></div></div></div>'
    )


FIGURES = {
    "ladder": ladder,
    "landmark": landmark,
    "bootstrap": bootstrap,
    "calendar": calendar,
    "infoladder": infoladder,
    "sources": sources,
    "tokens": tokens,
}

# --------------------------------------------------------------------------------------------------------------
# CSS (uses the page tokens: --fg --muted --rule --card --soft --accent and the --c-* series colours)
# --------------------------------------------------------------------------------------------------------------
CSS = r"""
.a-fig{margin:0}
.a-wide{min-width:620px}
.a-wide2{min-width:660px}
.a-svg svg,.a-wide svg{display:block;width:100%;height:auto}
.a-fig svg text{font:12px/1.2 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;fill:var(--muted)}
.a-fig svg .lbl,.a-fig svg .t-row,.a-fig svg .t-val{fill:var(--fg)}
.a-fig svg .t-head{fill:var(--fg);font-weight:600;font-size:13px}
.a-fig svg .t-note{font-size:11px}
.a-fig svg .t-val{font-variant-numeric:tabular-nums;font-size:12px}
.a-fig svg .axis{stroke:var(--rule);stroke-width:1.2;fill:none}
.a-fig svg .tick{stroke:var(--muted);stroke-width:1}
.a-fig svg .lead{stroke:var(--muted);stroke-width:1;stroke-dasharray:2 2}
.a-fig svg .mme{stroke:var(--c-amber);stroke-width:1.2;stroke-dasharray:4 3}
.a-fig svg .zero{stroke:var(--fg);stroke-width:1;opacity:.55}
.a-fig svg .l-train{fill:var(--c-blue)}.a-fig svg .l-val{fill:var(--c-violet)}.a-fig svg .l-test{fill:var(--c-red)}.a-fig svg .l-gap{fill:var(--c-grey)}
.s-train{fill:var(--c-blue);background:var(--c-blue)}.s-val{fill:var(--c-violet);background:var(--c-violet)}
.s-gap{fill:var(--c-grey);background:var(--c-grey)}.s-test{fill:var(--c-red);background:var(--c-red)}
.k-drift{fill:var(--c-amber-soft)}
.k-hb{fill:var(--c-grey-soft);stroke:var(--rule)}
.k-span{opacity:.9}
.k-inner{fill:none;stroke:var(--fg);stroke-width:1.2;stroke-dasharray:3 2}
.a-lab{opacity:.38}
.hatch-bg{fill:var(--card)}.hatch-ln{stroke:var(--c-violet);stroke-width:2.2}

/* legends and controls */
.a-legend{display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin:.6rem 0 0;font:.8rem/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--muted)}
.a-legend span{display:inline-flex;align-items:center;gap:.4rem}
.a-legend i{display:inline-block;width:.8rem;height:.8rem;border-radius:2px;border:1px solid var(--rule)}
.a-legend i.k-hist{background:var(--c-blue-soft);border-color:var(--c-blue)}
.a-legend i.k-emb{background:var(--c-amber);border-color:var(--c-amber)}
.a-legend i.k-out{background:var(--c-green-soft);border-color:var(--c-green)}
.a-legend i.k-ghost{background:transparent;border:1px dashed var(--c-green)}
.a-legend i.k-driftkey{background:var(--c-amber-soft);border-color:var(--c-amber)}
.a-legend i.b-offers{background:var(--c-amber);border-color:var(--c-amber)}
.a-legend i.b-market{background:var(--c-violet);border-color:var(--c-violet)}
.a-legend i.b-market.hatched{background:repeating-linear-gradient(45deg,var(--c-violet) 0 2px,var(--card) 2px 5px)}
.a-legend i.b-sem{background:var(--c-green);border-color:var(--c-green)}
.a-legend i.b-grey{background:var(--c-grey);border-color:var(--c-grey)}
.a-controls{display:flex;flex-wrap:wrap;align-items:center;gap:.6rem 1rem;margin:.7rem 0 0;font:.85rem/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.a-btn{font:inherit;font-weight:600;color:var(--accent);background:var(--card);border:1px solid var(--accent);border-radius:6px;padding:.3rem .8rem;cursor:pointer;min-height:2.2rem}
.a-btn:hover{background:var(--soft)}
.a-btn:focus-visible,.a-range input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.a-range{display:flex;align-items:center;gap:.6rem;flex:1 1 12rem;min-width:0;color:var(--muted)}
.a-range input{flex:1;min-width:0;accent-color:var(--accent)}
.a-out{font-variant-numeric:tabular-nums;color:var(--fg);font-weight:600;min-width:9rem}
.a-hint{color:var(--muted)}

/* figure 01: ladder */
.a-ladder{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem}
.a-rung{background:var(--card);border:1px solid var(--rule);border-radius:8px;padding:.75rem .8rem;display:flex;flex-direction:column;gap:.5rem;min-width:0;animation:a-sweep 9s ease-in-out infinite;animation-delay:calc(var(--i)*1.5s)}
.a-rung.is-here{border-color:var(--accent);background:var(--soft);animation:none}
.a-rung p{margin:0;font:.84rem/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--muted);flex:1}
.a-tag{font:700 .72rem/1.2 system-ui,sans-serif;letter-spacing:.07em;text-transform:uppercase;color:var(--accent)}
.a-meter-row{display:flex;justify-content:space-between;align-items:center;gap:.5rem;font:.72rem/1.2 system-ui,sans-serif;color:var(--muted)}
.a-meter{display:inline-flex;gap:3px}
.a-meter i{display:block;width:.9rem;height:.4rem;border-radius:1px;background:var(--rule)}
.a-meter i.on{background:var(--accent)}
.a-badge{align-self:flex-start;font:700 .72rem/1.2 system-ui,sans-serif;color:var(--bg);background:var(--accent);border-radius:999px;padding:.2rem .6rem;animation:a-pulse 2.4s ease-in-out infinite}
.a-axis{display:flex;align-items:center;gap:.7rem;margin:.6rem 0 0;font:.76rem/1.3 system-ui,sans-serif;color:var(--muted)}
.a-axis-line{flex:1;height:1px;background:var(--muted);position:relative}
.a-axis-line::after{content:"";position:absolute;right:0;top:-3px;border-left:6px solid var(--muted);border-top:3.5px solid transparent;border-bottom:3.5px solid transparent}
@keyframes a-sweep{0%,14%{border-color:var(--accent);background:var(--soft)}26%,100%{border-color:var(--rule);background:var(--card)}}
@keyframes a-pulse{0%,100%{opacity:1}50%{opacity:.65}}
@media (max-width:640px){.a-ladder{grid-template-columns:repeat(2,minmax(0,1fr))}}

/* figure 05: information ladder grid */
.a-grid{display:grid;grid-template-columns:minmax(6.2rem,10rem) repeat(5,minmax(0,1fr)) 1.7rem;grid-auto-rows:2.5rem;gap:3px;align-items:stretch;font:.8rem/1.25 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.a-grid .g-h{grid-row:1;display:flex;align-items:flex-end;justify-content:center;text-align:center;color:var(--muted);font-size:.72rem;padding-bottom:.2rem}
.a-grid .g-h{min-width:0;line-height:1.15}
.a-grid .g-short{display:none}
.a-grid .g-corner{justify-content:flex-start}
.a-grid .g-l{display:flex;flex-direction:column;justify-content:center;padding:0 .4rem;color:var(--muted);min-width:0;border-radius:4px;animation:a-scan 10s ease-in-out infinite;animation-delay:calc(var(--r)*.8s)}
.a-grid .g-l b{color:var(--fg);font-size:.9rem}
.a-grid .g-l span{font-size:.7rem;line-height:1.2}
.a-grid .g-l.prim b{color:var(--accent)}
.a-grid .g-q0{grid-column:2 / 7;display:flex;align-items:center;padding:0 .6rem;border:1px dashed var(--rule);border-radius:4px;color:var(--muted);font-size:.74rem}
.a-grid .g-c{border-radius:4px;background:var(--c-grey-soft);opacity:.55}
.a-grid .g-c.on,.a-grid .g-c.same{opacity:1}
.a-grid .c-act.on,.a-legend i.c-act.on{background:var(--c-grey);border-color:var(--c-grey)}
.a-grid .c-tgt.on,.a-legend i.c-tgt.on{background:var(--c-blue);border-color:var(--c-blue)}
.a-grid .c-vol.on,.a-legend i.c-vol.on{background:var(--c-amber);border-color:var(--c-amber)}
.a-grid .c-sem.on,.a-legend i.c-sem.on{background:var(--c-green);border-color:var(--c-green)}
.a-grid .c-trn.on,.a-legend i.c-trn.on{background:var(--c-violet);border-color:var(--c-violet)}
.a-grid .c-vol.same,.a-legend i.c-vol.same{background:repeating-linear-gradient(45deg,var(--c-amber) 0 3px,var(--card) 3px 7px);border-color:var(--c-amber)}
.a-grid .g-c.prim{box-shadow:0 0 0 1px var(--accent)}
.a-grid .g-br{grid-column:7;grid-row:4 / 8;border:2px solid var(--accent);border-left:0;border-radius:0 6px 6px 0;display:flex;align-items:center;justify-content:center;margin:2px 0}
.a-grid .g-br span{writing-mode:vertical-rl;transform:rotate(180deg);color:var(--accent);font-weight:700;font-size:.7rem;white-space:nowrap}
@keyframes a-scan{0%,5%{background:var(--soft)}13%,100%{background:transparent}}
@media (max-width:560px){.a-grid{grid-template-columns:minmax(4.6rem,6rem) repeat(5,minmax(0,1fr)) 1.4rem;font-size:.72rem}.a-grid .g-h{font-size:.64rem}.a-grid .g-long{display:none}.a-grid .g-short{display:inline}.a-grid .g-l span{font-size:.62rem}.a-grid .g-q0{font-size:.66rem}}

/* figure 04 and 08: svg animations (play when the figure is visible; static otherwise) */
.a-play-fig.is-play .a-orig{transform-box:fill-box;transform-origin:center bottom;animation:a-blip 9s ease-in-out infinite;animation-delay:calc(var(--k)*.22s)}
.a-play-fig.is-play .a-lab{animation:a-labblip 9s ease-in-out infinite;animation-delay:calc(var(--k)*.22s)}
@keyframes a-blip{0%,4%{transform:scaleY(1.45)}10%,100%{transform:scaleY(1)}}
@keyframes a-labblip{0%,4%{opacity:.9}10%,100%{opacity:.38}}
.a-bar{opacity:.92}
.b-offers{fill:var(--c-amber);background:var(--c-amber)}.b-market{fill:var(--c-violet);background:var(--c-violet)}
.b-sem{fill:var(--c-green);background:var(--c-green)}.b-grey{fill:var(--c-grey);background:var(--c-grey)}
.a-bar.hatched{fill:url(#a-hatch);stroke:var(--c-violet);stroke-width:1.2}
.a-wh{stroke:var(--fg);stroke-width:1.4}
.a-play-fig.is-play .a-bar{transform-box:fill-box;animation:a-grow 1.1s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--k)*.14s)}
.a-play-fig.is-play .a-bar[data-o="left"]{transform-origin:left center}
.a-play-fig.is-play .a-bar[data-o="right"]{transform-origin:right center}
.a-play-fig.is-play .a-wh{animation:a-fade .6s ease-out both;animation-delay:calc(var(--k)*.14s + .9s)}
@keyframes a-grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes a-fade{from{opacity:0}to{opacity:1}}

/* JS figures */
.a-svg:empty{min-height:12rem}
.a-svg svg .k-hist{fill:var(--c-blue-soft);stroke:var(--c-blue);stroke-width:1}
.a-svg svg .k-emb{fill:var(--c-amber)}
.a-svg svg .k-out{fill:var(--c-green-soft);stroke:var(--c-green);stroke-width:1}
.a-svg svg .k-ghost{fill:none;stroke:var(--c-green);stroke-dasharray:4 3}
.a-svg svg .u-line{stroke:var(--rule);stroke-width:1}
.a-svg svg .u-risk{fill:var(--c-grey)}
.a-svg svg .u-out{fill:none;stroke:var(--muted);stroke-width:1.6}
.a-svg svg .u-emb{fill:var(--c-amber)}
.a-svg svg .u-pos{fill:var(--c-green)}
.a-svg svg .u-text{fill:var(--fg);font-size:12px}
.a-svg svg .u-text.dim{fill:var(--muted)}
.a-svg svg .t-cur{fill:var(--fg);font-weight:600;font-size:13px}
.a-svg svg .o-train{fill:var(--c-blue)}.a-svg svg .o-val{fill:var(--c-violet)}.a-svg svg .o-gap{fill:var(--c-grey)}.a-svg svg .o-test{fill:var(--c-red)}
.a-svg svg .vline{stroke:var(--fg);stroke-width:1;stroke-dasharray:3 3;opacity:.6}
.a-bs svg .chip0{fill:var(--c-blue)}.a-bs svg .chip1{fill:var(--c-amber)}.a-bs svg .chip2{fill:var(--c-green)}
.a-bs svg .chip3{fill:var(--c-violet)}.a-bs svg .chip4{fill:var(--c-red)}.a-bs svg .chip5{fill:var(--c-grey)}
.a-bs svg .rl{stroke:var(--muted);stroke-width:1;opacity:.45}
.a-bs svg .hbar{fill:var(--accent);opacity:.75}
.a-bs svg .ciband{fill:var(--c-green);opacity:.16}
.a-bs svg .ciline{stroke:var(--c-green);stroke-width:1.8}
.a-bs svg .ptline{stroke:var(--fg);stroke-width:1.6}

/* figure 13 */
.a-tok{display:flex;flex-direction:column;gap:.9rem}
.a-stream{display:flex;flex-direction:column;gap:.4rem}
.a-slabel{font:600 .84rem/1.3 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--fg)}
.a-state{margin-left:.4rem;font-weight:400;color:var(--accent)}
.a-empty{border:1px dashed var(--rule);border-radius:6px;padding:.7rem .8rem;color:var(--muted);font:.84rem/1.3 system-ui,sans-serif;background:var(--card)}
.a-chips{display:flex;flex-wrap:wrap;gap:.4rem;padding:.7rem;border:1px solid var(--rule);border-radius:6px;background:var(--card)}
.a-chip{display:inline-flex;align-items:center;justify-content:center;gap:.25rem;width:2.7rem;height:2.1rem;border-radius:5px;font:600 .8rem/1 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--bg);will-change:transform}
.a-chip b{font-weight:800}
.a-chip.d-m{background:var(--c-violet)}.a-chip.d-o{background:var(--c-amber)}.a-chip.d-r{background:var(--c-blue)}
.a-tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(14rem,1fr));gap:.7rem}
.a-tile{display:flex;flex-direction:column;gap:.15rem;background:var(--card);border:1px solid var(--rule);border-radius:8px;padding:.7rem .9rem;min-width:0}
.a-tv{font:700 1.5rem/1.1 system-ui,sans-serif;color:var(--fg);font-variant-numeric:tabular-nums}
.a-tl{font:.8rem/1.35 system-ui,sans-serif;color:var(--muted)}
.a-tn{font:.8rem/1.35 system-ui,sans-serif;color:var(--fg);font-variant-numeric:tabular-nums}

@media (prefers-reduced-motion: reduce){
  .a-fig *{animation:none !important;transition:none !important}
}
"""

# --------------------------------------------------------------------------------------------------------------
# JS
# --------------------------------------------------------------------------------------------------------------
JS = r"""
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var RM = false;
  try { RM = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches); } catch (e) {}

  function el(tag, attrs, parent, text) {
    var n = document.createElementNS(NS, tag);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function whenVisible(node, on, off) {
    if (!('IntersectionObserver' in window)) { on(); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) on(); else if (off) off(); });
    }, { threshold: 0.3 });
    io.observe(node);
  }

  /* CSS-animated SVG figures: add .is-play only while visible, so the animation restarts on each entry */
  document.querySelectorAll('.a-play-fig').forEach(function (f) {
    if (RM) return;
    whenVisible(f, function () { f.classList.add('is-play'); }, function () { f.classList.remove('is-play'); });
  });

  /* ---------- Figure 02: landmarking ---------- */
  function landmark(root) {
    var host = root.querySelector('.a-svg');
    var slider = root.querySelector('input');
    var btn = root.querySelector('button');
    var out = root.querySelector('.a-out');
    var D0 = 1082, D1 = 1308, L = 16, R = 744, W = 760, H = 322;
    function X(d) { return L + (d - D0) * (R - L) / (D1 - D0); }
    var groups = [
      ['train', [1150, 1157, 1164, 1171, 1178, 1185, 1192, 1199, 1206, 1213, 1220]],
      ['val', [1235, 1242, 1249]],
      ['gap', [1256]],
      ['test', [1264, 1271, 1278, 1285, 1292]]
    ];
    var origins = [];
    groups.forEach(function (g) { g[1].forEach(function (d) { origins.push({ d: d, s: g[0] }); }); });
    var users = [
      { n: 'User A', a: 1189 }, { n: 'User B', a: 1241.8 }, { n: 'User C', a: 1250 },
      { n: 'User D', a: 1281 }, { n: 'User E', a: null }
    ];
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, 'aria-hidden': 'true' }, host);
    var dyn = null;
    // static layer: axis and ticks
    var ay = 292;
    el('line', { x1: L, y1: ay, x2: R, y2: ay, 'class': 'axis' }, svg);
    [1100, 1150, 1200, 1250, 1300].forEach(function (d) {
      el('line', { x1: X(d), y1: ay - 4, x2: X(d), y2: ay + 4, 'class': 'tick' }, svg);
      el('text', { x: X(d), y: ay + 32, 'text-anchor': 'middle' }, svg, String(d));
    });
    el('text', { x: L, y: ay + 18 }, svg, 'day ' + D0);
    el('text', { x: R, y: ay + 18, 'text-anchor': 'end' }, svg, 'day ' + D1);
    origins.forEach(function (o) { o.node = el('rect', { x: X(o.d) - 1.5, y: ay - 9, width: 3, height: 9, 'class': 'o-' + o.s }, svg); });
    users.forEach(function (u, i) {
      u.y = 96 + i * 38;
      el('line', { x1: L, y1: u.y, x2: R, y2: u.y, 'class': 'u-line' }, svg);
      u.mark = u.a == null ? null : el('path', { d: 'M' + X(u.a) + ' ' + (u.y - 8) + ' l6 8 l-6 8 l-6 -8 z' }, svg);
      u.txt = el('text', { x: L + 2, y: u.y - 9, 'class': 'u-text' }, svg);
    });
    dyn = el('g', {}, svg);

    function status(u, t) {
      var c = t - 0.5;
      if (u.a == null || u.a >= t + 14) return ['risk', 'at risk, no outcome in the window: label 0'];
      if (u.a < c) return ['out', 'adopted before the cutoff: left the risk set'];
      if (u.a < t) return ['emb', 'adopted inside the embargo: stays, label 0'];
      return ['pos', 'adopts inside the outcome window: label 1'];
    }
    var cur = 12;
    function draw(i) {
      cur = i;
      var o = origins[i], t = o.d, c = t - 0.5;
      while (dyn.firstChild) dyn.removeChild(dyn.firstChild);
      // window lane
      var wy = 30, wh = 26;
      el('rect', { x: X(c - 60), y: wy, width: X(c) - X(c - 60), height: wh, 'class': 'k-hist' }, dyn);
      el('text', { x: (X(c - 60) + X(c)) / 2, y: wy + 17, 'text-anchor': 'middle', 'class': 'u-text' }, dyn, 'history, 60 days');
      el('rect', { x: X(c), y: wy - 3, width: Math.max(3, X(t) - X(c)), height: wh + 6, 'class': 'k-emb' }, dyn);
      el('rect', { x: X(t), y: wy, width: X(t + 14) - X(t), height: wh, 'class': 'k-out' }, dyn);
      el('text', { x: (X(t) + X(t + 14)) / 2, y: wy + 17, 'text-anchor': 'middle', 'class': 'u-text' }, dyn, '14 d');
      el('text', { x: X(c) - 3, y: wy - 6, 'text-anchor': 'end', 'class': 'u-text dim' }, dyn, '12 h embargo');
      var prev = i > 0 ? origins[i - 1].d : null;
      if (prev !== null && t - prev < 14) {
        el('rect', { x: X(prev), y: wy + wh + 5, width: X(prev + 14) - X(prev), height: 6, 'class': 'k-ghost' }, dyn);
      }
      el('line', { x1: X(t), y1: wy + wh + 14, x2: X(t), y2: ay, 'class': 'vline' }, dyn);
      el('text', { x: R, y: 14, 'text-anchor': 'end', 'class': 't-cur' }, dyn, 'origin t = day ' + t + ', ' + (o.s === 'val' ? 'validation' : o.s === 'test' ? 'locked test' : o.s));
      el('rect', { x: X(t) - 3, y: ay - 14, width: 6, height: 14, 'class': 'o-' + o.s }, dyn);
      // users
      users.forEach(function (u) {
        var s = status(u, t);
        u.txt.textContent = u.n + ': ' + s[1];
        u.txt.setAttribute('class', 'u-text' + (s[0] === 'risk' ? ' dim' : ''));
        if (u.mark) u.mark.setAttribute('class', s[0] === 'risk' ? 'u-out' : s[0] === 'out' ? 'u-risk' : 'u-' + s[0]);
      });
      slider.value = i;
      out.textContent = 'day ' + t;
    }
    // adopted-before diamonds in grey ring; at-risk users with a later adoption show a grey ring too
    draw(cur);
    var timer = null, playing = !RM, visible = false;
    function tick() { draw((cur + 1) % origins.length); }
    function sync() {
      if (timer) { clearInterval(timer); timer = null; }
      if (playing && visible) timer = setInterval(tick, 1300);
      btn.textContent = playing ? 'Pause' : 'Play';
      btn.setAttribute('aria-pressed', playing ? 'true' : 'false');
    }
    btn.addEventListener('click', function () { playing = !playing; sync(); });
    slider.addEventListener('input', function () { playing = false; draw(parseInt(slider.value, 10)); sync(); });
    whenVisible(root, function () { visible = true; sync(); }, function () { visible = false; sync(); });
    sync();
  }

  /* ---------- Figure 03: paired user-cluster bootstrap ---------- */
  function bootstrap(root) {
    var host = root.querySelector('.a-svg');
    var btn = root.querySelector('button');
    var R0 = parseFloat(root.getAttribute('data-r')), LO = parseFloat(root.getAttribute('data-lo')), HI = parseFloat(root.getAttribute('data-hi'));
    var W = 640, H = 392, N = 1000, NU = 20;
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, 'aria-hidden': 'true' }, host);
    // deterministic generator
    var seed = 20260101;
    function rnd() { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; }
    // replicate values: quantiles of a skewed distribution through (2.5%, LO), (50%, R0), (97.5%, HI)
    var knots = [[0, LO - 4.4], [0.025, LO], [0.5, R0], [0.975, HI], [1, HI + 3.8]];
    function Q(u) {
      for (var i = 1; i < knots.length; i++) {
        if (u <= knots[i][0]) { var a = knots[i - 1], b = knots[i]; return a[1] + (b[1] - a[1]) * (u - a[0]) / (b[0] - a[0]); }
      }
      return knots[knots.length - 1][1];
    }
    var vals = [];
    for (var k = 0; k < N; k++) vals.push(Q((k + 0.5) / N));
    for (var j = N - 1; j > 0; j--) { var m = Math.floor(rnd() * (j + 1)); var tmp = vals[j]; vals[j] = vals[m]; vals[m] = tmp; }
    // geometry
    var hx0 = 40, hx1 = 600, hy0 = 352, hy1 = 232, XMAX = 20, BW = 0.5, NB = XMAX / BW;
    function HX(v) { return hx0 + v * (hx1 - hx0) / XMAX; }
    el('text', { x: 16, y: 18, 'class': 't-head' }, svg, 'Users in the test sample (illustrative)');
    el('text', { x: 16, y: 92, 'class': 't-head' }, svg, 'One resample: same size, drawn with replacement');
    el('text', { x: 16, y: 168, 'class': 't-note' }, svg, 'Score Q2 and Q5 on this same resample, then r = AP(Q5) / AP(Q2) − 1');
    var lines = [], orig = [], rs = [];
    for (var i = 0; i < NU; i++) lines.push(el('line', { x1: 40 + i * 28, y1: 56, x2: 40 + i * 28, y2: 110, 'class': 'rl' }, svg));
    for (i = 0; i < NU; i++) {
      orig.push(el('circle', { cx: 40 + i * 28, cy: 46, r: 9, 'class': 'chip' + (i % 6) }, svg));
      rs.push(el('circle', { cx: 40 + i * 28, cy: 120, r: 9, 'class': 'chip' + (i % 6) }, svg));
    }
    el('line', { x1: 40, y1: 186, x2: 600, y2: 186, 'class': 'axis' }, svg);
    var bars = [];
    for (var b = 0; b < NB; b++) bars.push(el('rect', { x: HX(b * BW) + 1, y: hy0, width: HX(BW) - hx0 - 2, height: 0, 'class': 'hbar' }, svg));
    el('line', { x1: hx0, y1: hy0, x2: hx1, y2: hy0, 'class': 'axis' }, svg);
    [0, 5, 10, 15, 20].forEach(function (v) {
      el('line', { x1: HX(v), y1: hy0, x2: HX(v), y2: hy0 + 4, 'class': 'tick' }, svg);
      el('text', { x: HX(v), y: hy0 + 18, 'text-anchor': 'middle' }, svg, v + '%');
    });
    el('line', { x1: HX(5), y1: hy1 - 6, x2: HX(5), y2: hy0, 'class': 'mme' }, svg);
    el('text', { x: HX(5) - 4, y: hy1 - 2, 'text-anchor': 'end', 'class': 't-note' }, svg, '+5% MME');
    el('line', { x1: HX(0), y1: hy1 - 6, x2: HX(0), y2: hy0, 'class': 'zero' }, svg);
    var counter = el('text', { x: hx1, y: 204, 'text-anchor': 'end', 'class': 't-cur' }, svg, '');
    el('text', { x: 300, y: hy0 + 36, 'text-anchor': 'middle' }, svg, 'relative AP change r over replicates');
    var result = el('g', {}, svg);

    function resample() {
      var used = [];
      for (var q = 0; q < NU; q++) used.push(0);
      for (var i2 = 0; i2 < NU; i2++) {
        var s = Math.floor(rnd() * NU);
        used[s]++;
        rs[i2].setAttribute('class', 'chip' + (s % 6));
        lines[i2].setAttribute('x1', 40 + s * 28);
        lines[i2].setAttribute('x2', 40 + i2 * 28);
      }
      for (var q2 = 0; q2 < NU; q2++) orig[q2].setAttribute('opacity', used[q2] ? 1 : 0.22);
    }
    var counts = new Array(NB);
    function paint(n) {
      for (var b = 0; b < NB; b++) counts[b] = 0;
      for (var q = 0; q < n; q++) { var bi = Math.min(NB - 1, Math.max(0, Math.floor(vals[q] / BW))); counts[bi]++; }
      for (var b3 = 0; b3 < NB; b3++) {
        var hgt = (hy0 - hy1) * counts[b3] / FULLMAX;
        bars[b3].setAttribute('y', hy0 - hgt); bars[b3].setAttribute('height', hgt);
      }
      counter.textContent = 'replicates: ' + n.toLocaleString('en-US') + ' / ' + N.toLocaleString('en-US');
    }
    // maximum bin height over the full set, so the scale does not jump during the animation
    var FULLMAX = 1, fc = new Array(NB); for (var z = 0; z < NB; z++) fc[z] = 0;
    for (var y = 0; y < N; y++) fc[Math.min(NB - 1, Math.max(0, Math.floor(vals[y] / BW)))]++;
    for (var z2 = 0; z2 < NB; z2++) if (fc[z2] > FULLMAX) FULLMAX = fc[z2];
    FULLMAX = FULLMAX * 1.08;

    function showResult(on) {
      while (result.firstChild) result.removeChild(result.firstChild);
      if (!on) return;
      el('rect', { x: HX(LO), y: hy1 - 4, width: HX(HI) - HX(LO), height: hy0 - hy1 + 4, 'class': 'ciband' }, result);
      el('line', { x1: HX(LO), y1: hy1 - 4, x2: HX(LO), y2: hy0, 'class': 'ciline' }, result);
      el('line', { x1: HX(HI), y1: hy1 - 4, x2: HX(HI), y2: hy0, 'class': 'ciline' }, result);
      el('line', { x1: HX(R0), y1: hy1 - 4, x2: HX(R0), y2: hy0, 'class': 'ptline' }, result);
      el('text', { x: HX(LO) - 4, y: hy1 - 8, 'text-anchor': 'end', 'class': 'u-text' }, result, '+' + LO.toFixed(1) + '%');
      el('text', { x: HX(HI) + 4, y: hy1 - 8, 'class': 'u-text' }, result, '+' + HI.toFixed(1) + '%');
      el('text', { x: HX(R0), y: hy1 - 8, 'text-anchor': 'middle', 'class': 'u-text' }, result, 'point +' + R0.toFixed(1) + '%');
      el('text', { x: HX(R0), y: hy1 - 28, 'text-anchor': 'middle', 'class': 't-cur' }, result, '95% interval');
    }
    var raf = null, manual = false;
    function finish() { paint(N); showResult(true); resample(); }
    function run() {
      if (raf) cancelAnimationFrame(raf);
      if (RM && !manual) { finish(); return; }
      showResult(false); var t0 = null, lastChip = 0;
      function step(ts) {
        if (t0 === null) t0 = ts;
        var p = Math.min(1, (ts - t0) / 9000);
        var n = Math.floor(N * (p * p * (3 - 2 * p)));
        paint(n);
        if (ts - lastChip > 110) { resample(); lastChip = ts; }
        if (p < 1) raf = requestAnimationFrame(step); else { finish(); raf = null; }
      }
      raf = requestAnimationFrame(step);
    }
    btn.addEventListener('click', function () { manual = true; run(); });
    var started = false;
    paint(N); showResult(true); resample();   // complete state at rest
    whenVisible(root, function () { if (!started && !RM) { started = true; run(); } });
  }

  /* ---------- Figure 13: shuffle the tokens ---------- */
  function tokens(root) {
    var box = root.querySelector('.a-chips');
    var chips = Array.prototype.slice.call(box.children);
    var btn = root.querySelector('button');
    var state = root.querySelector('.a-state');
    var perm = [7, 2, 10, 0, 5, 11, 3, 8, 1, 6, 9, 4];
    var shuffled = false, timer = null, visible = false, auto = !RM;
    function arrange(sh) {
      shuffled = sh;
      var first = chips.map(function (c) { return c.getBoundingClientRect(); });
      var order = sh ? perm.map(function (i) { return chips[i]; }) : chips.slice().sort(function (a, b) { return a.dataset.i - b.dataset.i; });
      order.forEach(function (c) { box.appendChild(c); });
      state.textContent = sh ? 'shuffled order' : 'original order';
      btn.textContent = sh ? 'Restore order' : 'Shuffle';
      btn.setAttribute('aria-pressed', sh ? 'true' : 'false');
      if (RM) return;
      chips.forEach(function (c, i) {
        var last = c.getBoundingClientRect();
        var dx = first[i].left - last.left, dy = first[i].top - last.top;
        if (dx || dy) {
          c.style.transition = 'none'; c.style.transform = 'translate(' + dx + 'px,' + dy + 'px)';
          c.getBoundingClientRect();
          c.style.transition = 'transform .8s cubic-bezier(.2,.7,.2,1)'; c.style.transform = '';
        }
      });
    }
    function sync() {
      if (timer) { clearInterval(timer); timer = null; }
      if (auto && visible) timer = setInterval(function () { arrange(!shuffled); }, 3200);
    }
    btn.addEventListener('click', function () { auto = false; sync(); arrange(!shuffled); });
    whenVisible(root, function () { visible = true; sync(); }, function () { visible = false; sync(); });
  }

  var init = { landmark: landmark, bootstrap: bootstrap, tokens: tokens };
  document.querySelectorAll('[data-anim]').forEach(function (n) {
    var f = init[n.getAttribute('data-anim')];
    if (f) { try { f(n); } catch (e) { if (window.console) console.error(e); } }
  });
})();
"""
