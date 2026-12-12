"""New figures of Article 1 (Signal), draft v1.3 (editorial restructure; no new result).

No model is trained and nothing is re-computed. Every number plotted is copied by hand from a committed report
(the `src` file, the `section` heading and the row `key` of each entry say where). `python make_figures_v13.py --check`
re-reads the reports as text and fails if a value or its confidence interval is not on the stated row. Nothing is
read from `artifacts/`.

Run from the repository root:

    POLARS_MAX_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 uv run python docs/articles/01-signal/make_figures_v13.py
    uv run python docs/articles/01-signal/make_figures_v13.py --check      # verify every entry against the reports
    uv run python docs/articles/01-signal/make_figures_v13.py --preview DIR # also write PNG previews (not committed)

Output: SVG files in `docs/articles/01-signal/figures/` (glyphs as paths, fixed hash salt, no date: deterministic bytes).

  fig8_cohort_comparison.svg  relative gain by cohort (all / no recent retail activity / never active / previously
                              active), core 60-day design and long-history design, with the base rate beside it
  fig9_short_vs_long.svg      first retail order, short against long history, the same learner (XGBoost), and the
                              difference with its interval
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"

R = "docs/results/"
TEST = R + "test_report.md"
X6T = R + "x6_test_report.md"


def C(r, lo, hi, src, key, section=None):
    """One estimate with its 95% CI and the place in a committed report where it is written.

    key: the start of the table row (or bullet) that holds it; section: heading line that precedes that row.
    """
    return dict(r=r, lo=lo, hi=hi, src=src, key=key, section=section)


def V(value, src, key, needle, section=None):
    """One plain value (a rate, a count or an AP) and the row that holds `needle`."""
    return dict(value=value, src=src, key=key, needle=needle, section=section)


# ---------------------------------------------------------------------------------------------------------
# Fig 8: cohorts, first retail order (A1), locked test.
#   core    = LightGBM, 60-day windows, r = AP_Q5 / AP_Q2 - 1 (saved core predictions)
#   long    = XGBoost-GPU, up to 365 days of history in both arms, r_L = AP_Q5L / AP_Q2L - 1
# ---------------------------------------------------------------------------------------------------------
_E0B = "### Core predictions re-analysed on test"
_E0B_ROW = "| A1 | 7,275,364 / 13,501 |"
_E1S = "### E1 secondary"
_E1S_ROW = "| A1 | +8.4% [+2.5%, +13.4%] |"

COHORT_ORDER = ["all", "naive", "never", "lapsed"]
COHORT_LABEL = {
    "all": "All users",
    "naive": "No recent retail activity\n(naive)",
    "never": "Never active\n(never observed)",
    "lapsed": "Previously active\n(lapsed)",
}
CORE = {  # docs/results/x6_test_report.md, E0b "Core predictions re-analysed on test", row A1 (all users also test_report.md)
    "all": C(10.5, 6.4, 15.2, TEST, "| A1 | 7,275,364 | 13,501 | 0.02342 | 0.02587 |", "## Primary: Q2 -> Q5"),
    "naive": C(40.1, 34.7, 46.5, X6T, _E0B_ROW, _E0B),
    "never": C(44.5, 38.0, 52.5, X6T, _E0B_ROW, _E0B),
    "lapsed": C(17.7, 6.7, 30.3, X6T, _E0B_ROW, _E0B),
}
LONG = {  # docs/results/x6_test_report.md, E1 (all users) and E1 secondary (cohorts), row A1
    "all": C(3.8, -1.0, 8.8, X6T, "| A1 (headline) | 0.02292 | 0.02378 |", "## E1 (PRIMARY)"),
    "naive": C(17.9, 14.1, 22.4, X6T, _E1S_ROW, _E1S),
    "never": C(50.5, 39.9, 66.6, X6T, _E1S_ROW, _E1S),
    "lapsed": C(3.4, -2.1, 9.4, X6T, _E1S_ROW, _E1S),
}
BASE_RATE = {  # positive rate of the cohort on the test (percent), docs/results/x6_test_report.md, "E0 table, test origins", A1
    "naive": V(0.15, X6T, "| test | 7,123,628 | 10,419 |", "0.15%", "# E0 table, test origins"),
    "never": V(0.11, X6T, "| test | 7,123,628 | 10,419 |", "0.11%", "# E0 table, test origins"),
    "lapsed": V(0.81, X6T, "| test | 7,123,628 | 10,419 |", "0.81%", "# E0 table, test origins"),
}
POSITIVES = {  # test positives (first retail order)
    "all": V(13501, X6T, "- A1: all 7,275,364 rows / 13,501 positives;", "13,501 positives"),
    "naive": V(10419, X6T, "- A1: all 7,275,364 rows / 13,501 positives;", "naive 7,123,628 / 10,419"),
    "never": V(7710, X6T, "- A1: all 7,275,364 rows / 13,501 positives;", "never 6,787,459 / 7,710"),
    "lapsed": V(2709, X6T, "- A1: all 7,275,364 rows / 13,501 positives;", "lapsed 336,169 / 2,709"),
}
AP_NOTE = {  # absolute AP of the all-users arms (the reports give no AP per cohort for these arms)
    "core": V("0.02342 to 0.02587", TEST, "| A1 | 7,275,364 | 13,501 | 0.02342 | 0.02587 |", "| 0.02342 | 0.02587 |",
              "## Primary: Q2 -> Q5"),
    "long": V("0.02292 to 0.02378", X6T, "| A1 (headline) | 0.02292 | 0.02378 |", "| 0.02292 | 0.02378 |", "## E1 (PRIMARY)"),
}

# ---------------------------------------------------------------------------------------------------------
# Fig 9: short against long history within the same learner (XGBoost), docs/results/x6_test_report.md, "E1 secondary"
# ---------------------------------------------------------------------------------------------------------
SHORT_LGBM = CORE["all"]  # LightGBM core, 60-day: the only LightGBM row (no long-history run with LightGBM)
SHORT_XGB = {
    "A1": C(8.4, 2.5, 13.4, X6T, "| A1 | +8.4% [+2.5%, +13.4%] |", _E1S),
    "B1": C(2.4, 0.8, 4.0, X6T, "| B1 | +2.4% [+0.8%, +4.0%] |", _E1S),
    "B2": C(2.8, 1.8, 3.8, X6T, "| B2 | +2.8% [+1.8%, +3.8%] |", _E1S),
}
LONG_XGB = {
    "A1": C(3.8, -1.0, 8.8, X6T, "| A1 (headline) | 0.02292 | 0.02378 |", "## E1 (PRIMARY)"),
    "B1": C(3.7, 1.9, 5.3, X6T, "| B1 | 0.02130 | 0.02208 |", "## E1 (PRIMARY)"),
    "B2": C(5.5, 4.3, 6.8, X6T, "| B2 | 0.03833 | 0.04045 |", "## E1 (PRIMARY)"),
}
DIFF = {  # r_L - r_short, percentage points
    "A1": C(-4.6, -8.9, 0.3, X6T, "| A1 | +8.4% [+2.5%, +13.4%] | -4.6 [-8.9, +0.3] |", _E1S),
    "B1": C(1.2, -0.7, 3.0, X6T, "| B1 | +2.4% [+0.8%, +4.0%] | +1.2 [-0.7, +3.0] |", _E1S),
    "B2": C(2.7, 1.6, 3.9, X6T, "| B2 | +2.8% [+1.8%, +3.8%] | +2.7 [+1.6, +3.9] |", _E1S),
}
OUTCOME_NAME = {"A1": "first retail order (A1)", "B1": "marketplace clickout (B1)", "B2": "offers clickout (B2)"}


# ---------------------------------------------------------------------------------------------------------
# Check: every entry against the committed reports (text only)
# ---------------------------------------------------------------------------------------------------------
def _fmt(e: dict, pts: bool = False) -> str:
    if pts:
        return f"{e['r']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"
    return f"{e['r']:+.1f}% [{e['lo']:+.1f}%, {e['hi']:+.1f}%]"


def _row(text: list[str], section: str | None, key: str) -> str | None:
    start = 0
    if section:
        idx = [i for i, line in enumerate(text) if line.startswith(section)]
        if not idx:
            return None
        start = idx[0]
    for line in text[start:]:
        if line.startswith(key) or (key.startswith("- ") and key in line):
            return line
    return None


def check() -> int:
    bad = 0
    cache: dict[str, list[str]] = {}

    def lines(src: str) -> list[str]:
        if src not in cache:
            cache[src] = (ROOT / src).read_text(encoding="utf-8").splitlines()
        return cache[src]

    entries: list[tuple[str, dict, str]] = []
    for name, tab in (("CORE", CORE), ("LONG", LONG), ("SHORT_XGB", SHORT_XGB), ("LONG_XGB", LONG_XGB)):
        for k, e in tab.items():
            entries.append((f"{name}[{k}]", e, _fmt(e)))
    for k, e in DIFF.items():
        entries.append((f"DIFF[{k}]", e, _fmt(e, pts=True)))
    for name, tab in (("BASE_RATE", BASE_RATE), ("POSITIVES", POSITIVES), ("AP_NOTE", AP_NOTE)):
        for k, e in tab.items():
            entries.append((f"{name}[{k}]", e, e["needle"]))
    for name, e, needle in entries:
        row = _row(lines(e["src"]), e.get("section"), e["key"])
        if row is None or needle not in row:
            print(f"FAIL {name}: {needle!r} not on row {e['key']!r} of {e['src']}")
            bad += 1
    print("check:", "all entries found on their report rows" if not bad else f"{bad} entries failed")
    return bad


# ---------------------------------------------------------------------------------------------------------
# Drawing (matplotlib is imported here so that --check works without it)
# ---------------------------------------------------------------------------------------------------------
# Okabe-Ito colour-blind-safe palette (as make_figures.py)
BLUE, VERM, ORANGE, SKY, GREEN, GREY, BLACK = "#0072B2", "#D55E00", "#E69F00", "#56B4E9", "#009E73", "#6b6b6b", "#000000"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 150,
        "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    return plt


def _save_svg(plt, fig, name: str, salt: str, preview: Path | None) -> None:
    with plt.rc_context({"svg.fonttype": "path", "svg.hashsalt": salt}):
        fig.savefig(OUT / name, format="svg", metadata={"Date": None})
    if preview is not None:
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / (name[:-4] + ".png"), dpi=110)
    plt.close(fig)


def _est(ax, y, e, col, mk, ms=6.5, lw=2.0):
    ax.plot([e["lo"], e["hi"]], [y, y], color=col, lw=lw, solid_capstyle="butt")
    ax.plot([e["r"]], [y], marker=mk, color=col, ms=ms, mec="white", mew=0.6)


def fig8(plt, preview):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [2.6, 1.0], "wspace": 0.06})
    n = len(COHORT_ORDER)
    for i, c in enumerate(COHORT_ORDER):
        y = n - 1 - i
        _est(ax, y + 0.17, CORE[c], VERM, "s")
        _est(ax, y - 0.17, LONG[c], BLUE, "o")
        for e, dy, col in ((CORE[c], 0.17, VERM), (LONG[c], -0.17, BLUE)):
            ax.text(e["hi"] + 1.0, y + dy, f"{e['r']:+.1f}% [{e['lo']:+.1f}%, {e['hi']:+.1f}%]", va="center", fontsize=7.5,
                    color=col)
    ax.axvline(0, color=BLACK, lw=0.9)
    ax.axvspan(-5, 5, color="#f0e6c8", alpha=0.45, lw=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{COHORT_LABEL[c]}\n{POSITIVES[c]['value']:,} positives" for c in COHORT_ORDER][::-1])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-8, 96)
    ax.set_xlabel("relative AP gain (%), 95% CI (cross-service model over target-history baseline)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Relative gain by cohort, first retail order, locked test")
    ax.plot([], [], marker="s", color=VERM, lw=2, label="Core design: LightGBM, 60-day windows")
    ax.plot([], [], marker="o", color=BLUE, lw=2, label="Long-history design: XGBoost, up to 365 days")
    ax.legend(loc="upper right", frameon=False)

    # base rate beside the gain
    for i, c in enumerate(COHORT_ORDER):
        y = n - 1 - i
        if c == "all":
            bx.text(0.02, y, "not reported\non the test", va="center", fontsize=7.5, color=GREY, style="italic")
        else:
            v = BASE_RATE[c]["value"]
            bx.barh(y, v, height=0.42, color=GREY)
            bx.text(v + 0.02, y, f"{v:.2f}%", va="center", fontsize=8.5)
    bx.set_xlim(0, 1.15)
    bx.set_ylim(-0.7, n - 0.3)
    bx.set_yticks([])
    bx.set_xlabel("base rate: share of rows with a first\nretail order in the next 14 days (%)")
    bx.set_title("Base rate")
    bx.grid(axis="y", visible=False)
    fig.text(0.01, 0.005,
             f"Shaded band: +-5% (MME). All-users AP, Q2 to Q5: {AP_NOTE['core']['value']} (core), "
             f"Q2L to Q5L: {AP_NOTE['long']['value']} (long history). The reports give no AP per cohort for these arms.\n"
             "Never = never observed (retail history starts at day 730). Gains are relative: a large gain on a tiny base rate "
             "is not a large number of extra adopters.", fontsize=7.2, color=GREY, va="bottom")
    fig.subplots_adjust(left=0.20, right=0.985, top=0.90, bottom=0.25)
    _save_svg(plt, fig, "fig8_cohort_comparison.svg", "signal-a1-fig8", preview)


def fig9(plt, preview):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1.7, 1.0], "wspace": 0.62})
    rows = [
        ("LightGBM, 60 days (core)", SHORT_LGBM, GREY, "D"),
        ("XGBoost, 60 days", SHORT_XGB["A1"], VERM, "s"),
        ("XGBoost, up to 365 days", LONG_XGB["A1"], BLUE, "o"),
    ]
    n = len(rows)
    for i, (label, e, col, mk) in enumerate(rows):
        y = n - 1 - i
        _est(ax, y, e, col, mk)
        ax.text(e["hi"] + 0.5, y, f"{e['r']:+.1f}% [{e['lo']:+.1f}%, {e['hi']:+.1f}%]", va="center", fontsize=8, color=col)
    ax.axvline(0, color=BLACK, lw=0.9)
    ax.axvspan(-5, 5, color="#f0e6c8", alpha=0.45, lw=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-3, 30)
    ax.set_xlabel("relative AP gain (%), 95% CI")
    ax.grid(axis="y", visible=False)
    ax.set_title("First retail order: same learner, short against long history")
    ax.plot([24.5, 25.2, 25.2, 24.5], [1, 1, 0, 0], color=GREY, lw=0.9)
    ax.text(25.6, 0.5, "same\nlearner", fontsize=7.5, color=GREY, ha="left", va="center")

    rows2 = [(f"{OUTCOME_NAME[o]}", DIFF[o], VERM if o == "A1" else GREY, "s" if o == "A1" else "o") for o in ("A1", "B1", "B2")]
    m = len(rows2)
    for i, (label, e, col, mk) in enumerate(rows2):
        y = m - 1 - i
        _est(bx, y, e, col, mk)
        bx.text(e["hi"] + 0.4, y, f"{e['r']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]", va="center", fontsize=8, color=col)
    bx.axvline(0, color=BLACK, lw=0.9)
    bx.set_yticks(range(m))
    bx.set_yticklabels([r[0] for r in rows2][::-1])
    bx.set_ylim(-0.7, m - 0.3)
    bx.set_xlim(-11, 15)
    bx.set_xlabel("long minus short (points), 95% CI")
    bx.grid(axis="y", visible=False)
    bx.set_title("Difference, same learner")
    fig.text(0.01, 0.005,
             "Shaded band: +-5% (MME). The A1 difference has an interval that contains 0, so a decline is not established. "
             "The long-history arm also adds reviews, so the arms differ by the long windows plus reviews.\n"
             "Locked test, XGBoost-GPU, seed 17. The MME does not apply to a difference of two gains. LightGBM was not run with long history.",
             fontsize=7.2, color=GREY, va="bottom")
    fig.subplots_adjust(left=0.19, right=0.985, top=0.88, bottom=0.27)
    _save_svg(plt, fig, "fig9_short_vs_long.svg", "signal-a1-fig9", preview)


def main() -> None:
    if "--check" in sys.argv:
        raise SystemExit(1 if check() else 0)
    if check():
        raise SystemExit("refusing to draw: an entry is not on its report row")
    preview = Path(sys.argv[sys.argv.index("--preview") + 1]) if "--preview" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    plt = _mpl()
    for f in (fig8, fig9):
        f(plt, preview)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
