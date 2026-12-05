"""Article 1 draft v1: every number in the article and in the figures is on a committed report.

1. `a1.json` headline entries appear in `article.md` exactly as `a1.json` formats them.
2. Every "r [lo, hi]" with a percent sign in `article.md` appears verbatim in a committed report.
3. Every value plotted by `make_figures.py` is on the stated row of the stated report (with its CI, and Holm p when given).
4. No CI that contains 0 is written next to an effect word in the article (light lexical guard).
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "docs" / "articles" / "01-signal"
ARTICLE = (ART_DIR / "article.md").read_text()
DOC = json.loads((Path(__file__).with_name("a1.json")).read_text())

# the only allowed sources of numbers (see the task of the article)
SOURCES = [
    "a1_v1.0.md", "test_report.md", "trackm_test_report.md", "trackm_tuned_report.md", "e17_test_report.md",
    "e17_val_report.md", "x2_val_report.md", "x4_val_report.md", "m2c_report.md", "m2b_report.md", "e15_report.md",
    "e15_conclusion.md", "e1_8_replication_val.md", "m2b_conclusion.md", "m2c_conclusion.md", "trackm_tuned_conclusion.md",
    "trackm_report.md", "x1_val_report.md", "x1_test_report.md",
    "x5_leak_diagnostic.md", "x5_val_report.md", "x5_test_report.md",
]
CORPUS = "\n".join((ROOT / "docs" / "results" / n).read_text() for n in SOURCES)
CORPUS += "\n" + "\n".join(p.read_text() for p in (ROOT / "docs" / "prereg").glob("*.md"))
CORPUS_NORM = CORPUS.replace("% | [", "% [")  # tables that keep r and its CI in two cells

CI_RE = re.compile(r"[+-]\d+\.\d%\s\[[+-]\d+\.\d%,\s[+-]\d+\.\d%\]")


def _fmt(e: dict) -> str:
    return f"{e['r_pct']:+.1f}% [{e['lo_pct']:+.1f}%, {e['hi_pct']:+.1f}%]"


def _load_figures():
    spec = importlib.util.spec_from_file_location("a1_make_figures", ART_DIR / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # matplotlib is only imported inside the drawing functions
    return mod


FIG = _load_figures()


@pytest.mark.parametrize("e", DOC["entries"], ids=[e["id"] for e in DOC["entries"]])
def test_headline_in_article(e):
    assert _fmt(e) in ARTICLE, f"{e['id']}: {_fmt(e)} not in article.md"


def test_every_ci_in_article_is_in_a_report():
    found = CI_RE.findall(ARTICLE)
    assert len(found) > 40, "the article should carry its numbers with CIs"
    missing = sorted({m for m in found if m not in CORPUS_NORM})
    assert not missing, f"not in any committed report: {missing}"


def _section_lines(text: str, section: str | None) -> list[str]:
    lines = text.splitlines()
    if section is None:
        return lines
    start = next(i for i, ln in enumerate(lines) if ln.startswith(section))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
    return lines[start:end]


ESTIMATES = FIG.all_estimates()


@pytest.mark.parametrize("i", range(len(ESTIMATES)))
def test_figure_value_on_report_row(i):
    e = ESTIMATES[i]
    lines = _section_lines((ROOT / e["src"]).read_text(), e["section"])
    rows = [ln for ln in lines if e["key"] in ln]
    assert rows, f"row not found: {e['src']} {e['section']} {e['key']}"
    need = FIG.needle(e)
    assert any(need in ln for ln in rows), f"{need} not on row {e['key']} of {e['src']}"


def test_figure_ladder_ap_on_test_report():
    lines = _section_lines((ROOT / FIG.TEST).read_text(), "## Ladder AP")
    for o, vals in FIG.TEST_LADDER_AP.items():
        row = f"| {o} | " + " | ".join(f"{v:.5f}" for v in vals) + " |"
        assert any(row in ln for ln in lines), row


def test_no_ci_containing_zero_beside_effect_words():
    # a sentence that states an effect ("improves", "gain of", "raises") must not carry a CI that straddles 0
    bad = []
    for sent in re.split(r"(?<=[.;])\s+", ARTICLE):
        if not re.search(r"\b(improves?|raises?|lifts?|increases?)\b", sent, re.I):
            continue
        if re.search(r"inconclusive|not determined|contains? 0|not an effect|does not|no direction|not established|not claimed|not robust|flip", sent, re.I):
            continue
        for m in CI_RE.findall(sent):
            lo, hi = (float(x) for x in re.findall(r"[+-]\d+\.\d", m)[1:])
            if lo <= 0 <= hi:
                bad.append(m)
    assert not bad, bad
