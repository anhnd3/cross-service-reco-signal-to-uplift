"""Article 1 draft v1.2: every number in the article and in the figures is on a committed report.

Checks 1, 2 and 4 run on BOTH texts: the portfolio article (`article.md`) and the full technical report
(`technical_report.md`).

1. `a1.json` headline entries appear in the text exactly as `a1.json` formats them.
2. Every "r [lo, hi]" with a percent sign in the text appears verbatim in a committed report.
3. Every value plotted by `make_figures.py` and drawn by `anim_figures.py` is on the stated row of the stated report
   (with its CI, and Holm p when given).
4. No CI that contains 0 is written next to an effect word in the text (light lexical guard).
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "docs" / "articles" / "01-signal"
TEXTS = {name: (ART_DIR / f"{name}.md").read_text() for name in ("article", "technical_report")}
DOC = json.loads((Path(__file__).with_name("a1.json")).read_text())

# the only allowed sources of numbers (see the task of the article)
SOURCES = [
    "a1_v1.0.md", "test_report.md", "trackm_test_report.md", "trackm_tuned_report.md", "e17_test_report.md",
    "e17_val_report.md", "x2_val_report.md", "x4_val_report.md", "m2c_report.md", "m2b_report.md", "e15_report.md",
    "e15_conclusion.md", "e1_8_replication_val.md", "m2b_conclusion.md", "m2c_conclusion.md", "trackm_tuned_conclusion.md",
    "trackm_report.md", "x1_val_report.md", "x1_test_report.md",
    "x5_leak_diagnostic.md", "x5_val_report.md", "x5_test_report.md",
    "x6_e0a_audit.md", "x6_leak_diagnostic.md", "x6_val_report.md", "x6_test_report.md",
]
CORPUS = "\n".join((ROOT / "docs" / "results" / n).read_text() for n in SOURCES)
CORPUS += "\n" + "\n".join(p.read_text() for p in (ROOT / "docs" / "prereg").glob("*.md"))
CORPUS_NORM = CORPUS.replace("% | [", "% [")  # tables that keep r and its CI in two cells

CI_RE = re.compile(r"[+-]\d+\.\d%\s\[[+-]\d+\.\d%,\s[+-]\d+\.\d%\]")


def _fmt(e: dict) -> str:
    return f"{e['r_pct']:+.1f}% [{e['lo_pct']:+.1f}%, {e['hi_pct']:+.1f}%]"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ART_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # anim_figures imports make_figures by file path
    spec.loader.exec_module(mod)  # matplotlib is only imported inside the drawing functions
    return mod


FIG = _load_module("make_figures", "make_figures.py")


@pytest.mark.parametrize("name", list(TEXTS))
@pytest.mark.parametrize("e", DOC["entries"], ids=[e["id"] for e in DOC["entries"]])
def test_headline_in_article(name, e):
    assert _fmt(e) in TEXTS[name], f"{e['id']}: {_fmt(e)} not in {name}.md"


@pytest.mark.parametrize("name", list(TEXTS))
def test_every_ci_in_article_is_in_a_report(name):
    found = CI_RE.findall(TEXTS[name])
    assert len(found) > 40, "the text should carry its numbers with CIs"
    missing = sorted({m for m in found if m not in CORPUS_NORM})
    assert not missing, f"not in any committed report: {missing}"


def _section_lines(text: str, section: str | None) -> list[str]:
    lines = text.splitlines()
    if section is None:
        return lines
    start = next(i for i, ln in enumerate(lines) if ln.startswith(section))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
    return lines[start:end]


ANIM = _load_module("a1_anim_figures", "anim_figures.py")
ESTIMATES = FIG.all_estimates() + ANIM.all_estimates()


@pytest.mark.parametrize("i", range(len(ESTIMATES)))
def test_figure_value_on_report_row(i):
    e = ESTIMATES[i]
    lines = _section_lines((ROOT / e["src"]).read_text(), e["section"])
    rows = [ln for ln in lines if e["key"] in ln]
    assert rows, f"row not found: {e['src']} {e['section']} {e['key']}"
    need = FIG.needle(e)
    assert any(need in ln for ln in rows), f"{need} not on row {e['key']} of {e['src']}"


@pytest.mark.parametrize("src,needle", ANIM.LITERALS)
def test_animated_figure_design_numbers_on_report(src, needle):
    assert needle in (ROOT / src).read_text(), f"{needle!r} not in {src}"


def test_figure_ladder_ap_on_test_report():
    lines = _section_lines((ROOT / FIG.TEST).read_text(), "## Ladder AP")
    for o, vals in FIG.TEST_LADDER_AP.items():
        row = f"| {o} | " + " | ".join(f"{v:.5f}" for v in vals) + " |"
        assert any(row in ln for ln in lines), row


@pytest.mark.parametrize("name", list(TEXTS))
def test_no_ci_containing_zero_beside_effect_words(name):
    # a sentence that states an effect ("improves", "gain of", "raises") must not carry a CI that straddles 0
    bad = []
    for sent in re.split(r"(?<=[.;])\s+", TEXTS[name]):
        if not re.search(r"\b(improves?|raises?|lifts?|increases?)\b", sent, re.I):
            continue
        if re.search(r"inconclusive|not determined|contains? 0|not an effect|does not|no direction|not established|not claimed|not robust|flip", sent, re.I):
            continue
        for m in CI_RE.findall(sent):
            lo, hi = (float(x) for x in re.findall(r"[+-]\d+\.\d", m)[1:])
            if lo <= 0 <= hi:
                bad.append(m)
    assert not bad, bad
