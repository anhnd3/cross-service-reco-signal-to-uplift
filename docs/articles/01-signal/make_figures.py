"""Figures of Article 1 (Signal), draft v1.2.

No model is trained and nothing is re-computed. Every number plotted is copied by hand from a committed report
(the `src` file and the row `key` of each entry say where); `tests/regression/test_a1_article.py` re-reads those
reports and fails if a value or its confidence interval is not on the stated row. Nothing is read from `artifacts/`.

Run from the repository root:

    POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 19 uv run python docs/articles/01-signal/make_figures.py

Output: PNG files (150 dpi) in `docs/articles/01-signal/figures/`.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
DPI = 150

R = "docs/results/"
TEST = R + "test_report.md"
M2B = R + "m2b_report.md"
E17T = R + "e17_test_report.md"
X4 = R + "x4_val_report.md"
E15 = R + "e15_report.md"
X6V = R + "x6_val_report.md"
X6T = R + "x6_test_report.md"

OUTCOMES = ["A1", "B1", "B2"]
OUTCOME_NAMES = {"A1": "A1 retail first order", "B1": "B1 marketplace clickout", "B2": "B2 offers clickout"}


def C(r, lo, hi, src, key, fmt="inline", section=None, p=None):
    """One estimate with its 95% CI and the place in a committed report where it is written.

    fmt: 'inline' -> "+10.5% [+6.4%, +15.2%]"; 'cols' -> "+7.7% | [+3.9%, +10.9%]" (separate table cells);
    'pts' -> "+36.4 [+28.3, +44.6]" (percentage points). p: Holm p printed right after the CI on the same row.
    """
    return dict(r=r, lo=lo, hi=hi, src=src, key=key, fmt=fmt, section=section, p=p)


# ---------------------------------------------------------------------------------------------------------
# Fig 1: ladder. AP on the locked test (test_report.md, "Ladder AP (E-dep)"); Q0 is not reported on the test.
# ---------------------------------------------------------------------------------------------------------
LADDER_RUNGS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
TEST_LADDER_AP = {  # source: docs/results/test_report.md, table "Ladder AP (E-dep)", columns q1..q6
    "A1": [0.01716, 0.02342, 0.02346, 0.02325, 0.02587, 0.02545],
    "B1": [0.01559, 0.02197, 0.02193, 0.02206, 0.02255, 0.02252],
    "B2": [0.03449, 0.03987, 0.04026, 0.04020, 0.04067, 0.04074],
}
TEST_PRIMARY = {  # source: test_report.md, "Primary: Q2 -> Q5" (rows start with outcome, rows, positives, AP Q2, AP Q5)
    "A1": C(10.5, 6.4, 15.2, TEST, "| A1 | 7,275,364 | 13,501 | 0.02342 | 0.02587 |"),
    "B1": C(2.6, 1.3, 3.9, TEST, "| B1 | 7,030,319 | 33,700 | 0.02197 | 0.02255 |"),
    "B2": C(2.0, 1.2, 2.8, TEST, "| B2 | 5,427,907 | 68,068 | 0.03987 | 0.04067 |"),
}
# Ladder steps on val (m2b_report.md section 1, tables "A1/B1/B2: ladder steps"; columns r | 95% CI)
_STEP_NAMES = ["Q2 -> Q3", "Q3 -> Q4", "Q4 -> Q5", "Q5 -> Q6"]
_STEP_KEYS = ["| Q2 -> Q3 (ntv: representation only) |", "| Q3 -> Q4 (volume split across sources) |",
              "| Q4 -> Q5 (source semantics) |", "| Q5 -> Q6 (F_transition) |"]
_STEP_VALS = {
    "A1": [(-0.3, -2.9, 2.4), (-0.7, -3.7, 2.3), (8.8, 5.8, 11.6), (-0.6, -2.6, 1.4)],
    "B1": [(0.7, -0.2, 1.8), (-0.4, -1.4, 0.6), (1.9, 0.5, 3.1), (-0.2, -1.5, 0.9)],
    "B2": [(0.4, 0.1, 0.8), (0.0, -0.4, 0.4), (1.3, 0.8, 1.9), (0.4, -0.0, 0.7)],
}
VAL_STEPS = {
    o: [C(*v, M2B, k, "cols", section=f"### {o}: ladder steps") for v, k in zip(_STEP_VALS[o], _STEP_KEYS)]
    for o in OUTCOMES
}
VAL_Q1Q2 = {  # off-scale step, quoted in the figure as text
    "A1": C(32.3, 24.8, 40.4, M2B, "| Q1 -> Q2 (F_tgt) |", "cols", section="### A1: ladder steps"),
    "B1": C(48.2, 43.1, 54.6, M2B, "| Q1 -> Q2 (F_tgt) |", "cols", section="### B1: ladder steps"),
    "B2": C(12.1, 11.0, 13.2, M2B, "| Q1 -> Q2 (F_tgt) |", "cols", section="### B2: ladder steps"),
}
VAL_Q2Q5 = {
    "A1": C(7.7, 3.9, 10.9, M2B, "| **Q2 -> Q5 (primary)** |", "cols", section="### A1: ladder steps"),
    "B1": C(2.3, 0.7, 3.8, M2B, "| **Q2 -> Q5 (primary)** |", "cols", section="### B1: ladder steps"),
    "B2": C(1.7, 1.0, 2.4, M2B, "| **Q2 -> Q5 (primary)** |", "cols", section="### B2: ladder steps"),
}

# ---------------------------------------------------------------------------------------------------------
# Fig 2: transfer cells on the locked test (test_report.md, "Transfer cells"); p = Holm p per target as in the run
# ---------------------------------------------------------------------------------------------------------
_T = "| {o} | transfer_{m}_{s} |"
TRANSFER = {  # (mode, source, target) -> estimate
    ("add", "marketplace", "A1"): C(3.3, 0.3, 6.9, TEST, _T.format(o="A1", m="add", s="marketplace"), p=0.076),
    ("add", "offers", "A1"): C(7.1, 3.6, 11.3, TEST, _T.format(o="A1", m="add", s="offers"), p=0.004),
    ("loo", "marketplace", "A1"): C(-3.0, -5.8, -0.1, TEST, _T.format(o="A1", m="loo", s="marketplace"), p=0.076),
    ("loo", "offers", "A1"): C(-6.4, -9.2, -3.1, TEST, _T.format(o="A1", m="loo", s="offers"), p=0.004),
    ("add", "retail", "B1"): C(1.1, -0.0, 2.2, TEST, _T.format(o="B1", m="add", s="retail"), p=0.208),
    ("add", "offers", "B1"): C(1.6, 0.5, 2.7, TEST, _T.format(o="B1", m="add", s="offers"), p=0.008),
    ("loo", "retail", "B1"): C(-1.0, -2.0, 0.1, TEST, _T.format(o="B1", m="loo", s="retail"), p=0.234),
    ("loo", "offers", "B1"): C(-1.5, -2.5, -0.4, TEST, _T.format(o="B1", m="loo", s="offers"), p=0.070),
    ("add", "retail", "B2"): C(0.2, -0.5, 0.8, TEST, _T.format(o="B2", m="add", s="retail"), p=1.000),
    ("add", "marketplace", "B2"): C(1.9, 1.0, 2.7, TEST, _T.format(o="B2", m="add", s="marketplace"), p=0.008),
    ("loo", "retail", "B2"): C(-0.2, -0.6, 0.3, TEST, _T.format(o="B2", m="loo", s="retail"), p=1.000),
    ("loo", "marketplace", "B2"): C(-1.8, -2.5, -1.1, TEST, _T.format(o="B2", m="loo", s="marketplace"), p=0.008),
}
SOURCES = ["retail", "marketplace", "offers"]
TARGET_DOMAIN = {"A1": "retail", "B1": "marketplace", "B2": "offers"}

# ---------------------------------------------------------------------------------------------------------
# Fig 3: cohorts. Test: pooled (primary), naive Q2->Q5 (K1), naive Q4->Q5 (comparator), interaction (K1).
#        Val (m2b_report.md section 3): naive / aware / highintent.
# ---------------------------------------------------------------------------------------------------------
K1_NAIVE = {  # test_report.md, "K1: naive cohort and interaction"; row starts "| A1 | +40.1%"
    "A1": C(40.1, 34.7, 46.5, TEST, "| A1 | +40.1% [+34.7%, +46.5%] | 10,419 |"),
    "B1": C(6.5, -3.2, 16.6, TEST, "| B1 | +6.5% [-3.2%, +16.6%] | 6,498 |"),
    "B2": C(11.8, -7.5, 23.8, TEST, "| B2 | +11.8% [-7.5%, +23.8%] | 3,226 |"),
}
K1_INTERACTION = {  # percentage points
    "A1": C(36.4, 28.3, 44.6, TEST, "| A1 | +40.1% [+34.7%, +46.5%] | 10,419 |", "pts"),
    "B1": C(4.0, -5.4, 14.8, TEST, "| B1 | +6.5% [-3.2%, +16.6%] | 6,498 |", "pts"),
    "B2": C(9.8, -9.3, 21.8, TEST, "| B2 | +11.8% [-7.5%, +23.8%] | 3,226 |", "pts"),
}
NAIVE_Q4Q5 = {  # test_report.md, "T-ECD naive-cohort comparator Q4 -> Q5"
    "A1": C(37.9, 32.8, 44.1, TEST, "| A1 | 7,123,628 | 10,419 |"),
    "B1": C(6.0, -1.4, 17.1, TEST, "| B1 | 3,070,633 | 6,498 |"),
    "B2": C(12.5, -0.8, 24.3, TEST, "| B2 | 935,298 | 3,226 |"),
}
VAL_COHORTS = {  # m2b_report.md section 3, columns r | 95% CI
    ("A1", "naive"): C(31.0, 22.8, 37.7, M2B, "| A1 | naive | 4,148,979 |", "cols"),
    ("A1", "aware"): C(7.0, -1.8, 16.8, M2B, "| A1 | aware | 58,252 |", "cols"),
    ("A1", "highintent"): C(1.2, -4.8, 7.2, M2B, "| A1 | highintent | 27,967 |", "cols"),
    ("B1", "naive"): C(9.3, 5.5, 13.3, M2B, "| B1 | naive | 1,825,144 |", "cols"),
    ("B1", "aware"): C(2.2, 0.2, 4.2, M2B, "| B1 | aware | 2,273,589 |", "cols"),
    ("B1", "highintent"): C(1.0, -5.9, 6.9, M2B, "| B1 | highintent | 15,800 |", "cols"),
    ("B2", "naive"): C(16.1, 4.4, 23.7, M2B, "| B2 | naive | 510,649 |", "cols"),
    ("B2", "aware"): C(1.7, 1.0, 2.4, M2B, "| B2 | aware | 2,717,964 |", "cols"),
    ("B2", "highintent"): C(3.2, -0.8, 7.5, M2B, "| B2 | highintent | 25,950 |", "cols"),
}

# ---------------------------------------------------------------------------------------------------------
# Fig 4: controls on val. (a) m2b_report.md section 4 (Q5 scored with source columns missing / permuted, relative to Q5);
#        (b) e15_report.md (matched event budget, r = AP_M / AP_T - 1).
# ---------------------------------------------------------------------------------------------------------
_CK = {"A1": "| A1 | +7.7% |", "B1": "| B1 | +2.3% |", "B2": "| B2 | +1.7% |"}
CONTROL_Q5 = {  # (outcome, 'missing'|'permuted') -> Q5 -> Q5 change
    ("A1", "missing"): C(-15.1, -18.5, -11.4, M2B, _CK["A1"], section="## 4. Controls"),
    ("A1", "permuted"): C(-37.3, -40.7, -33.0, M2B, _CK["A1"], section="## 4. Controls"),
    ("B1", "missing"): C(-8.7, -10.3, -6.7, M2B, _CK["B1"], section="## 4. Controls"),
    ("B1", "permuted"): C(-8.1, -9.8, -6.2, M2B, _CK["B1"], section="## 4. Controls"),
    ("B2", "missing"): C(-6.2, -7.1, -5.3, M2B, _CK["B2"], section="## 4. Controls"),
    ("B2", "permuted"): C(-10.3, -11.3, -9.4, M2B, _CK["B2"], section="## 4. Controls"),
}
_E = lambda o, n, rows, r, lo, hi: C(r, lo, hi, E15, f"| {o} | {n} | {rows} |")  # noqa: E731
E15_CELLS = {  # (outcome, N) -> r (M vs T)
    ("A1", 20): _E("A1", 20, "40,794", -5.7, -14.1, 3.5),
    ("A1", 50): _E("A1", 50, "29,266", -0.8, -9.3, 8.0),
    ("A1", 100): _E("A1", 100, "21,791", 7.0, -2.2, 20.1),
    ("B1", 20): _E("B1", 20, "716,393", -3.0, -6.5, 0.8),
    ("B1", 50): _E("B1", 50, "278,584", -4.6, -9.5, 0.3),
    ("B1", 100): _E("B1", 100, "103,670", -4.1, -11.3, 3.5),
    ("B2", 20): _E("B2", 20, "623,068", 5.3, 3.0, 7.7),
    ("B2", 50): _E("B2", 50, "269,428", 1.9, -0.9, 5.1),
    ("B2", 100): _E("B2", 100, "100,946", 1.0, -2.7, 4.8),
}

# ---------------------------------------------------------------------------------------------------------
# Fig 5: robustness r_L. (a) E1.7 on the locked test (e17_test_report.md); (b) X4 on val (x4_val_report.md, Reading 1)
# Fig 6: ceiling c_L (x4_val_report.md, Reading 2). r_L and c_L are different readings and are never merged.
# ---------------------------------------------------------------------------------------------------------
E17_ROWS = [  # (label, variant name in the report, tier)
    ("main, S3 (primary)", "main", "S3"),
    ("main + refit with val, S3", "main + refit with val", "S3"),
    ("main, S2", "main", "S2"),
    ("main_v1, S2", "main_v1", "S2"),
    ("B30, S2", "B30", "S2"),
    ("B90, S2", "B90", "S2"),
    ("W90, S2", "W90", "S2"),
    ("H28, S2", "H28", "S2"),
    ("g48, S2", "g48", "S2"),
]
_E17 = {  # (outcome, label) -> (r, lo, hi); e17_test_report.md main table
    ("A1", 0): (10.5, 6.4, 15.2), ("B1", 0): (2.6, 1.3, 3.9), ("B2", 0): (2.0, 1.2, 2.8),
    ("A1", 1): (9.6, 5.9, 13.4), ("B1", 1): (1.3, -0.1, 2.7), ("B2", 1): (2.4, 1.6, 3.1),
    ("A1", 2): (7.9, -3.1, 17.9), ("B1", 2): (2.3, -1.6, 5.6), ("B2", 2): (3.3, 1.4, 5.3),
    ("A1", 3): (8.3, -1.7, 18.3), ("B1", 3): (-2.2, -6.6, 1.2), ("B2", 3): (3.0, 1.2, 5.1),
    ("A1", 4): (6.0, -4.4, 17.5), ("B1", 4): (-0.1, -3.7, 3.9), ("B2", 4): (3.0, 1.1, 5.2),
    ("A1", 5): (5.0, -5.4, 14.3), ("B1", 5): (-0.4, -5.4, 3.9), ("B2", 5): (4.3, 2.3, 6.4),
    ("A1", 6): (6.0, -7.3, 19.1), ("B1", 6): (0.2, -3.1, 4.3), ("B2", 6): (3.2, 1.3, 5.4),
    ("A1", 7): (14.2, 6.0, 22.4), ("B1", 7): (3.5, -0.0, 6.9), ("B2", 7): (2.9, 1.3, 4.5),
    ("A1", 8): (7.8, -3.0, 19.8), ("B1", 8): (2.8, -1.2, 6.5), ("B2", 8): (2.4, 0.7, 4.2),
}
E17_TEST = {
    (o, i): C(*_E17[(o, i)], E17T, f"| {name} | {tier} | {o} |")
    for o in OUTCOMES for i, (_, name, tier) in enumerate(E17_ROWS)
}
X4_ARMS = ["LightGBM (locked)", "TabM", "XGBoost (GPU)", "Ensemble (z-score)"]
_X4_NAMES = ["LightGBM (locked, main run)", "TabM", "XGBoost (GPU)", "Ensemble (z-score weighted)"]
_X4_R = {
    "A1": [(7.7, 3.5, 11.1), (10.1, 5.6, 14.1), (10.3, 6.5, 14.7), (10.1, 5.6, 14.1)],
    "B1": [(2.3, 0.7, 3.8), (-0.3, -2.1, 1.3), (1.2, -0.8, 3.4), (0.1, -1.7, 1.8)],
    "B2": [(1.7, 1.0, 2.5), (1.2, 0.5, 1.9), (3.0, 2.1, 4.1), (1.7, 0.9, 2.6)],
}
X4_RL = {
    (o, i): C(*_X4_R[o][i], X4, f"| {o} | {_X4_NAMES[i]} |", section="## Reading 1")
    for o in OUTCOMES for i in range(4)
}
_X4_C = {  # c_L = AP_Q5(L) / AP_Q5(LGBM) - 1
    "A1": [(-10.4, -14.4, -6.2), (-9.0, -12.5, -5.3), (-10.4, -14.4, -6.2), (-7.3, -11.1, -3.6)],
    "B1": [(-10.0, -12.3, -7.9), (-4.6, -6.5, -2.9), (-6.2, -8.2, -4.4), (-4.8, -6.7, -2.9)],
    "B2": [(-1.8, -2.4, -1.0), (-2.0, -2.6, -1.2), (-1.3, -1.9, -0.6), (-1.0, -1.6, -0.3)],
}
_X4C_NAMES = ["TabM", "XGBoost (GPU)", "Ensemble (z-score weighted)", "Ensemble (rank average)"]
X4C_ARMS = ["TabM", "XGBoost (GPU)", "Ensemble (z-score)", "Ensemble (rank avg.)"]
X4_CL = {
    (o, i): C(*_X4_C[o][i], X4, f"| {o} | {_X4C_NAMES[i]} |", section="## Reading 2")
    for o in OUTCOMES for i in range(4)
}


# ---------------------------------------------------------------------------------------------------------
# Fig 7: X6 long lookback, r_L = AP(Q5L) / AP(Q2L) - 1, seed 17 (x6_val_report.md and x6_test_report.md, "## E1 (PRIMARY)").
# The A1 row is labelled "A1 (headline)" in the reports.
# ---------------------------------------------------------------------------------------------------------
_X6_RL = {  # (split, outcome) -> (r, lo, hi)
    ("val", "A1"): (9.1, 4.7, 13.6), ("val", "B1"): (2.4, 0.3, 4.6), ("val", "B2"): (6.2, 5.0, 7.4),
    ("test", "A1"): (3.8, -1.0, 8.8), ("test", "B1"): (3.7, 1.9, 5.3), ("test", "B2"): (5.5, 4.3, 6.8),
}
X6_RL = {
    (sp, o): C(*_X6_RL[(sp, o)], X6V if sp == "val" else X6T, "| A1 (headline) |" if o == "A1" else f"| {o} |",
               section="## E1 (PRIMARY)")
    for sp in ("val", "test") for o in OUTCOMES
}


# ---------------------------------------------------------------------------------------------------------
# Everything that a figure shows and the report row it comes from (used by the regression test)
# ---------------------------------------------------------------------------------------------------------
def all_estimates() -> list[dict]:
    est: list[dict] = []
    for table in (TEST_PRIMARY, VAL_Q1Q2, VAL_Q2Q5, K1_NAIVE, K1_INTERACTION, NAIVE_Q4Q5, VAL_COHORTS, CONTROL_Q5,
                  E15_CELLS, E17_TEST, X4_RL, X4_CL, TRANSFER, X6_RL):
        est.extend(table.values())
    for steps in VAL_STEPS.values():
        est.extend(steps)
    return est


def needle(e: dict) -> str:
    r, lo, hi = e["r"], e["lo"], e["hi"]
    if e["fmt"] == "pts":
        s = f"{r:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    elif e["fmt"] == "cols":
        s = f"{r:+.1f}% | [{lo:+.1f}%, {hi:+.1f}%]"
    else:
        s = f"{r:+.1f}% [{lo:+.1f}%, {hi:+.1f}%]"
    if e["p"] is not None:
        s += f" | {e['p']:.3f} |"
    return s


# ---------------------------------------------------------------------------------------------------------
# Drawing (matplotlib is imported here so that the test can import the data above without it)
# ---------------------------------------------------------------------------------------------------------
# Okabe-Ito colour-blind-safe palette
BLUE, VERM, ORANGE, SKY, GREEN, GREY, BLACK = "#0072B2", "#D55E00", "#E69F00", "#56B4E9", "#009E73", "#6b6b6b", "#000000"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": DPI, "savefig.dpi": DPI,
        "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    return plt


def _forest(ax, rows, xlabel=None, mme=False, ylabels=True):
    """rows: list of (label, estimate, colour, marker). Top row first."""
    n = len(rows)
    for i, (label, e, col, mk) in enumerate(rows):
        y = n - 1 - i
        ax.plot([e["lo"], e["hi"]], [y, y], color=col, lw=2.0, solid_capstyle="butt")
        ax.plot([e["r"]], [y], marker=mk, color=col, ms=6, mec="white", mew=0.6)
    ax.axvline(0, color=BLACK, lw=0.9)
    if mme:
        ax.axvspan(-5, 5, color="#f0e6c8", alpha=0.45, lw=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1] if ylabels else [])
    ax.set_ylim(-0.7, n - 0.3)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig1(plt):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), gridspec_kw={"height_ratios": [1, 1.15]})
    for j, o in enumerate(OUTCOMES):
        ax = axes[0, j]
        ap = TEST_LADDER_AP[o]
        cols = [GREY, BLUE, GREY, GREY, VERM, GREY]
        ax.bar(LADDER_RUNGS, ap, color=cols, width=0.65)
        for x, v in zip(LADDER_RUNGS, ap):
            ax.text(x, v, f"{v:.4f}" if o != "A1" else f"{v:.4f}", ha="center", va="bottom", fontsize=7)
        ax.set_ylim(0, max(ap) * 1.3)
        ax.set_title(f"{OUTCOME_NAMES[o]}")
        ax.set_ylabel("AP on the locked test (PR-AUC, macro)" if j == 0 else "")
        p = TEST_PRIMARY[o]
        ax.text(0.03, 0.95, f"Q2 to Q5: r = {p['r']:+.1f}% [{p['lo']:+.1f}%, {p['hi']:+.1f}%]", transform=ax.transAxes,
                va="top", fontsize=8, color=VERM, fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax = axes[1, j]
        rows = [(n, e, BLUE, "o") for n, e in zip(_STEP_NAMES, VAL_STEPS[o])]
        rows.insert(2, ("Q2 -> Q5 (val)", VAL_Q2Q5[o], BLUE, "D"))
        rows.insert(3, ("Q2 -> Q5 (test)", TEST_PRIMARY[o], VERM, "s"))
        _forest(ax, rows, xlabel="relative AP change r (%), 95% CI", mme=True, ylabels=(j == 0))
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        q = VAL_Q1Q2[o]
        ax.text(0.98, 0.03, f"Q1 -> Q2 (val), off scale:\n{q['r']:+.1f}% [{q['lo']:+.1f}%, {q['hi']:+.1f}%]",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=BLUE)
    axes[1, 0].set_ylabel("")
    fig.suptitle("Information ladder. Top: AP per rung on the locked test (Q0 is not reported on the test; point values, "
                 "no CI in the report).\nBottom: ladder steps with 95% CI; blue = val (discovery), red = locked test; "
                 "shaded band = +-5% (MME).", fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "fig1_ladder.png")
    plt.close(fig)


def fig2(plt):
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.13, right=0.90, wspace=0.62, top=0.80, bottom=0.18)
    cmap = plt.get_cmap("PuOr_r")  # purple (negative) to orange (positive); colour-blind safe
    norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)
    titles = {"add": "Add one source to Q2:\nr = AP(Q2 + source) / AP(Q2) - 1",
              "loo": "Leave one source out of Q5:\nr = AP(Q5 without source) / AP(Q5) - 1"}
    for ax, mode in zip(axes, ["add", "loo"]):
        ax.grid(False)
        for ci, tgt in enumerate(OUTCOMES):
            for ri, src in enumerate(SOURCES):
                x, y = ci, ri
                if src == TARGET_DOMAIN[tgt]:
                    ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc="#eeeeee", ec="white", lw=2))
                    ax.text(x, y, "target\ndomain", ha="center", va="center", fontsize=7, color=GREY)
                    continue
                e = TRANSFER[(mode, src, tgt)]
                weak = (e["lo"] <= 0 <= e["hi"]) or e["p"] >= 0.05
                ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, fc=cmap(norm(e["r"])), ec="white", lw=2,
                                           hatch="///" if weak else None))
                ax.text(x, y, f"{e['r']:+.1f}%\n[{e['lo']:+.1f}, {e['hi']:+.1f}]\np Holm {e['p']:.3f}", ha="center",
                        va="center", fontsize=7.5, fontstyle="italic" if weak else "normal",
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.2) if weak else None)
        ax.set_xlim(-.5, 2.5)
        ax.set_ylim(2.5, -.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"target {o}\n({TARGET_DOMAIN[o]})" for o in OUTCOMES])
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"source: {s}" for s in SOURCES])
        ax.set_title(titles[mode])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.92, 0.18, 0.015, 0.62])
    fig.colorbar(sm, cax=cax, label="relative AP change r (%)")
    fig.suptitle("Transfer by source domain on the locked test, with 95% CI. Hatched and italic: the 95% CI contains 0 or "
                 "Holm p >= 0.05, so no direction is claimed.\nIn the leave-one-out panel a negative value means that removing "
                 "the source lowers AP.", fontsize=9, y=0.98)
    fig.savefig(OUT / "fig3_transfer.png")
    plt.close(fig)
    _ = np


def fig3(plt):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={"height_ratios": [1.6, 0.6]})
    for j, o in enumerate(OUTCOMES):
        ax = axes[0, j]
        rows = [
            ("test: pooled Q2 -> Q5", TEST_PRIMARY[o], VERM, "s"),
            ("test: naive, Q2 -> Q5", K1_NAIVE[o], VERM, "o"),
            ("test: naive, Q4 -> Q5", NAIVE_Q4Q5[o], ORANGE, "^"),
            ("val: naive, Q2 -> Q5", VAL_COHORTS[(o, "naive")], BLUE, "o"),
            ("val: aware, Q2 -> Q5", VAL_COHORTS[(o, "aware")], SKY, "o"),
            ("val: high-intent, Q2 -> Q5", VAL_COHORTS[(o, "highintent")], GREEN, "o"),
        ]
        _forest(ax, rows, xlabel="relative AP change r (%), 95% CI", mme=True, ylabels=(j == 0))
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
        ax.set_title(OUTCOME_NAMES[o])
        ax = axes[1, j]
        _forest(ax, [("test: interaction naive - non-naive", K1_INTERACTION[o], VERM, "s")],
                xlabel="interaction (percentage points), 95% CI", ylabels=(j == 0))
        e = K1_INTERACTION[o]
        ax.set_xlim(min(e["lo"], 0) - 4, e["hi"] + 4)
    fig.suptitle("Cohorts. Naive = no event in the target domain in the 60-day window. Red = locked test, blue/green = val "
                 "(the naive effect is a val discovery).\nShaded band = +-5% (MME); the interaction is read against 0 only. "
                 "No `aware` estimate is reported on the test.", fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "fig2_cohorts.png")
    plt.close(fig)


def fig4(plt):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    for j, o in enumerate(OUTCOMES):
        ax = axes[0, j]
        rows = [("Q5 scored with source\ncolumns missing", CONTROL_Q5[(o, "missing")], BLUE, "o"),
                ("Q5 scored with source\ncolumns permuted", CONTROL_Q5[(o, "permuted")], VERM, "s")]
        _forest(ax, rows, xlabel="change of AP relative to Q5 (%), 95% CI", ylabels=(j == 0))
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        ax.set_xlim(lo - 3, 3)
        ax.set_title(OUTCOME_NAMES[o])
        ax = axes[1, j]
        rows = [(f"N = {n}", E15_CELLS[(o, n)], BLUE if E15_CELLS[(o, n)]["lo"] > 0 else GREY, "o") for n in (20, 50, 100)]
        _forest(ax, rows, xlabel="r = AP_M / AP_T - 1 (%), 95% CI", mme=True, ylabels=(j == 0))
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        ax.set_xlim(min(lo, -5.5) - 1, max(hi, 5.5) + 1)
    axes[0, 0].set_ylabel("")
    fig.suptitle("Controls on val. Top: the model does use the source columns (scoring Q5 with them missing or permuted lowers "
                 "AP).\nBottom: matched event budget E1.5 (half of the last N target events replaced by source events), "
                 "subpopulation only; blue = CI above 0, grey = CI contains 0.", fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "fig4_controls.png")
    plt.close(fig)


def fig5(plt):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), gridspec_kw={"height_ratios": [1.5, 0.8]})
    for j, o in enumerate(OUTCOMES):
        ax = axes[0, j]
        rows = []
        for i, (label, _, tier) in enumerate(E17_ROWS):
            col = VERM if tier == "S3" else ORANGE
            rows.append((label, E17_TEST[(o, i)], col, "s" if tier == "S3" else "o"))
        _forest(ax, rows, xlabel="r = AP_Q5 / AP_Q2 - 1 (%), 95% CI", mme=True, ylabels=(j == 0))
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        ax.set_xlim(min(lo, -5) - 2, max(hi, 5) + 2)  # always show 0 and the MME band
        ax.set_title(OUTCOME_NAMES[o])
        ax = axes[1, j]
        rows = [(a, X4_RL[(o, i)], BLUE if i == 0 else GREEN, "D" if i == 0 else "o") for i, a in enumerate(X4_ARMS)]
        _forest(ax, rows, xlabel="r_L = AP_Q5(L) / AP_Q2(L) - 1 (%), 95% CI", mme=True, ylabels=(j == 0))
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        ax.set_xlim(min(lo, -5) - 2, max(hi, 5) + 2)  # always show 0 and the MME band
    fig.suptitle("Robustness of the cross-domain gain r. Top: calendars and refit on the locked test (red = tier S3, orange = "
                 "tier S2 with 20% of users, wider CIs).\nBottom: other learner classes, val only (X4), r_L per learner against its "
                 "own Q2. Shaded band = +-5% (MME).", fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "fig5_robustness.png")
    plt.close(fig)


def fig6(plt):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for j, o in enumerate(OUTCOMES):
        ax = axes[j]
        rows = [(a, X4_CL[(o, i)], VERM, "o") for i, a in enumerate(X4C_ARMS)]
        _forest(ax, rows, xlabel="c_L (%), 95% CI", ylabels=(j == 0))
        ax.axvline(6.4, color=GREEN, lw=1.2, ls="--")
        lo = min(e["lo"] for _, e, _, _ in rows)
        ax.set_xlim(lo - 2, 8)
        ax.set_title(OUTCOME_NAMES[o])
    fig.suptitle("Ceiling (reading 2 of X4, val only): no learner reaches LightGBM Q5 (dashed green line = +6.4%, the threshold for "
                 "'better scorer').\nThis is a different reading from the robustness figure and does not say whether the cross-domain signal exists.",
                 fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "fig6_ceiling.png")
    plt.close(fig)


def fig7(plt):
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
    for j, o in enumerate(OUTCOMES):
        ax = axes[j]
        rows = [("test (locked)", X6_RL[("test", o)], VERM, "s"), ("validation", X6_RL[("val", o)], BLUE, "o")]
        _forest(ax, rows, xlabel="r_L = AP_Q5L / AP_Q2L - 1 (%), 95% CI", mme=True, ylabels=(j == 0))
        ax.axvline(5, color=GREEN, lw=1.2, ls="--")
        lo = min(e["lo"] for _, e, _, _ in rows)
        hi = max(e["hi"] for _, e, _, _ in rows)
        ax.set_xlim(min(lo, -5) - 2, max(hi, 5) + 2)  # always show 0 and the MME band
        ax.set_title(OUTCOME_NAMES[o])
    fig.suptitle("Long lookback (X6): the cross-service gain when both arms see up to 365 days of history. Shaded band = +-5%; "
                 "dashed green line = +5%, the minimal meaningful effect.\nA1 on the test is inconclusive (interval contains 0).",
                 fontsize=9, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig7_longlookback.png")
    # SVG twin for the text-only portfolio publish route: glyphs as paths (no font needed), fixed salt (deterministic ids)
    with plt.rc_context({"svg.fonttype": "path", "svg.hashsalt": "signal-a1-fig7"}):
        fig.savefig(OUT / "fig7_longlookback.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt = _mpl()
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f(plt)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
