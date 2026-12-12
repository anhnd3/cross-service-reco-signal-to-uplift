"""Build the portfolio-site page of Article 1 v1.2 from the PUBLISHED v1.1 page and `article.md`.

The page on https://anhnd3.github.io/research-portfolio/articles/cross-service-signal/ is not the output of `build_html.py`
(it has its own hero, product overview, research brief, status text and references). v1.2 therefore starts from the
published v1.1 HTML, keeps its wording, and applies a fixed list of edits (each must match exactly once):

- version and dates (v1.1 -> v1.2, modified 2026-12-12; the published date stays 2026-12-06);
- the new section 10 (X6) and the renumbered Key takeaways (11), rendered from `article.md` with the same renderer;
- the qualifier in the central answer, evidence boundary, KPI cards, in-brief list, research brief, JSON-LD abstract,
  takeaways, practical conclusion, scope of inference and status;
- the "What changed in v1.2" note and the Table 10 caption fix.

Usage (from the repository root; the base file is the published v1.1 page of the portfolio repository):

    nice -n 19 .venv/bin/python docs/articles/01-signal/make_portfolio_page.py --base /path/to/portfolio/articles/cross-service-signal/index.html --out docs/articles/01-signal/portfolio

Output: <out>/index.html. The figures stay in `figures/` (copy `fig7_longlookback.svg` next to the page's `figures/`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("build_html", HERE / "build_html.py")
bh = importlib.util.module_from_spec(spec)
sys.modules["build_html"] = bh
spec.loader.exec_module(bh)

MODIFIED = "2026-12-12"
MODIFIED_LONG = "12 December 2026"
REPO = "https://github.com/anhnd3/cross-service-reco-signal-to-uplift"


def blocks(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(r"^:::\s*(\w+)\s*(.*)$", lines[i])
        if not m:
            i += 1
            continue
        j = i + 1
        while lines[j].strip() != ":::":
            j += 1
        out[(m.group(1) + " " + m.group(2)).strip()] = "\n".join(lines[i + 1:j])
        i = j + 1
    return out


def inline(md_text: str) -> str:
    h = markdown.markdown(md_text.strip())
    return re.sub(r"^<p>(.*)</p>$", r"\1", h, flags=re.DOTALL)


class Patcher:
    def __init__(self, html: str):
        self.html = html

    def sub(self, old: str, new: str, count: int = 1) -> None:
        n = self.html.count(old)
        if n != count:
            sys.exit(f"patch anchor found {n} times (expected {count}): {old[:90]!r}")
        self.html = self.html.replace(old, new)


def section10_html(article: str) -> str:
    start = article.index("## 10 Does it survive a longer lookback?")
    end = article.index("## 11 Key takeaways")
    md = markdown.Markdown(
        extensions=["tables", "toc", "sane_lists"],
        extension_configs={"toc": {"slugify": bh.slugify, "toc_depth": "2-3"}},
    )
    body = md.convert(article[start:end])
    bh.N_ANIM, bh.N_PNG = 0, 1  # this fragment holds one PNG figure (Figure 14)
    # the portfolio page links the SVG twin of Figure 14 (the repository is published through a text-only route)
    assert body.count("figures/fig7_longlookback.png") == 1
    body = body.replace("figures/fig7_longlookback.png", "figures/fig7_longlookback.svg")
    body = bh.figures_to_html(body, linked=True)
    body = bh.tables_to_html(body)
    body = bh.link_citations(body, 39)
    return bh.section_numbers(body).strip() + "\n"


def build(base_html: str, article: str) -> str:
    b = blocks(article)
    p = Patcher(base_html)

    # version, dates, structured data
    p.sub('<meta content="2026-12-06" property="article:modified_time"/>', f'<meta content="{MODIFIED}" property="article:modified_time"/>')
    p.sub('"dateModified":"2026-12-06"', f'"dateModified":"{MODIFIED}"')
    p.sub('"version":"1.1"', '"version":"1.2"')
    p.sub("/* Editorial v1.1 ", "/* Editorial v1.2 ")
    p.sub('Published v1.1 · <time datetime="2026-12-06">6 December 2026</time>', f'Published v1.2 · <time datetime="{MODIFIED}">{MODIFIED_LONG}</time>')
    x6_abstract = (" With a long lookback on both sides the A1 gain on the test is +3.8% (95% CI -1.0% to +8.8%), inconclusive; "
                   "the A1 gain is 4.6 points lower than without the long lookback, though that difference is not determined (interval [-8.9, +0.3]).")
    p.sub("Zvuk → MegaMarket replication is inconclusive.", "Zvuk → MegaMarket replication is inconclusive." + x6_abstract, count=2)  # JSON-LD abstract and the copyable brief

    # central answer and evidence boundary
    central = [q for q in re.split(r"\n\s*\n", b["central"].strip())]
    qualifier = next(q for q in central if q.startswith("One qualifier"))
    p.sub('gains are positive but small.</p><p class="metric-note">', f'gains are positive but small.</p><p>{inline(qualifier)}</p><p class="metric-note">')
    sentence = re.search(r"A later extension, X6 .*?committed\.", b["boundary Evidence boundary"]).group(0)
    p.sub("A replication on a second pair, Zvuk to MegaMarket, was run and is inconclusive.</p>",
          f"A replication on a second pair, Zvuk to MegaMarket, was run and is inconclusive. {sentence}</p>")

    # KPI cards (the five new lines of the article's KPI block)
    kpi_lines = b["kpi Evidence at a glance"].strip().split("\n")[-5:]
    cards = ""
    for line in kpi_lines:
        v, lab, note = [x.strip() for x in line.split("|", 2)]
        cards += f'<div class="kpi"><span class="kv">{bh.esc(v)}</span><span class="kl">{bh.esc(lab)}</span><span class="kn">{bh.esc(note)}</span></div>'
    p.sub("neither confirmation nor equivalence.</span></div></div></section>", "neither confirmation nor equivalence.</span></div>" + cards + "</div></section>")

    # in brief and the "What changed" note
    new_bullets = [ln[2:] for ln in b["brief In brief"].split("\n") if ln.startswith("- ") and any(
        ln[2:].startswith(s) for s in ("A long lookback qualifies", "The A1 gain is smaller", "Reviews, receipts"))]
    assert len(new_bullets) == 3
    lis = "".join(f"<li>{inline(x)}</li>\n" for x in new_bullets)
    p.sub("<li>All results are predictive associations from one ecosystem. LightGBM Q5 is the scorer handed to Article 2.</li>\n</ul></section>",
          lis + "<li>All results are predictive associations from one ecosystem. LightGBM Q5 is the scorer handed to Article 2.</li>\n</ul></section>\n"
          '<aside class="callout" id="what-changed"><p class="blk-label">What changed in v1.2</p>' + bh.md_html(b["callout What changed in v1.2"]) + "</aside>")

    # research brief (copyable text) already patched through x6_abstract; reading path and contents
    p.sub("Detailed evidence · 04–09 →", "Detailed evidence · 04–10 →")
    sec10 = section10_html(article)
    sec10_id = re.search(r'<h2 id="([^"]+)"', sec10).group(1)
    p.sub('<li><a href="#key-takeaways"><span class="n">10</span>',
          f'<li><a href="#{sec10_id}"><span class="n">10</span><span>Does it survive a longer lookback?</span></a></li>'
          '<li><a href="#key-takeaways"><span class="n">11</span>')

    # small text fixes in sections 01 and 02
    p.sub("Sections 04 to 09 rest on five design choices", "Sections 04 to 10 rest on five design choices")
    p.sub("Reviews are dropped (too few positives). Price is anonymised and not used in the core ladder; the payments extension in section 09 is the exception.",
          "Reviews are dropped from the core ladder (too few positives); the extension in section 10 adds them as a feature block. Price is anonymised and not used in the core ladder; "
          "the payments extension in section 09 and the receipts block in section 10 are the exceptions.")

    # Table 10 caption
    p.sub('<p class="caption"><b>Table 10.</b> Q5 to Q5 + P (XGBoost-GPU), seed 17; AP values are test. A1 is primary.</p>',
          '<p class="caption"><b>Table 10.</b> Q5 to Q5 + P (XGBoost-GPU), seed 17. AP values are test values from XGBoost, so they differ from the LightGBM values of Table 07; '
          "compare the relative change within this table. A1 is primary.</p>")

    # new section 10 and renumbered takeaways
    p.sub('<h2 id="key-takeaways"><span class="sec-num">10</span>', sec10 + '<h2 id="key-takeaways"><span class="sec-num">11</span>')

    # takeaways, practical conclusion, scope of inference
    tk = b["takeaways"]
    worked = re.search(r"^5\. (.*)$", tk, flags=re.M).group(1)
    falls = [re.search(rf"^{n}\. (.*)$", tk, flags=re.M).group(1) for n in (7, 8)]
    p.sub("<li>Order adds little: a bag of events carries most of what the sequence models read.</li>\n</ol>",
          f"<li>Order adds little: a bag of events carries most of what the sequence models read.</li>\n<li>{inline(worked)}</li>\n</ol>")
    p.sub("the schema has only anonymised price and brand.</li>\n</ol>",
          "the schema has only anonymised price and brand.</li>\n" + "".join(f"<li>{inline(x)}</li>\n" for x in falls) + "</ol>")
    for label in ("Practical conclusion", "Scope of inference"):
        old = re.search(rf'<aside class="callout"><p class="blk-label">{label}</p>.*?</aside>', p.html, flags=re.S).group(0)
        p.sub(old, f'<aside class="callout"><p class="blk-label">{label}</p>{bh.md_html(b["callout " + label])}</aside>')

    # status and provenance
    old = re.search(r'<div class="status"><p><strong>Release and evidence\.</strong>.*?</p>', p.html, flags=re.S).group(0)
    new = (f'<div class="status"><p><strong>Release and evidence.</strong> This v1.2 publication adds the X6 long-lookback extension to the Signal study and closes it at its reported scope. '
           f'Core results are pinned at <a href="{REPO}/tree/a1-v1.0"><code>a1-v1.0</code></a>; the design was registered at '
           f'<a href="{REPO}/blob/a1-prereg/docs/prereg/a1_signal.md"><code>a1-prereg</code></a>. X4, X5 and X6 have separate registration files (X6: '
           f'<a href="{REPO}/blob/a1-x6-prereg/docs/prereg/a1_x6_signal_ext.md"><code>a1-x6-prereg</code></a>, registered on 10 December 2026 before any X6 result) and the X4 and X5 amendments. '
           f'Dated deviations are preserved in the registrations, including one for X6 (12 December 2026: a reader fix in the label-audit stage, no change to any number). '
           f'X2b, X3 and the unused holdouts remain deferred; the only new test results in v1.2 are the X6 results of section 10, scored once. '
           f'The X6 reports are <a href="{REPO}/blob/main/docs/results/x6_test_report.md">the test report</a> and the validation, label-audit and leakage-diagnostic reports beside it.</p>')
    p.sub(old, new)
    return p.html


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="the published v1.1 page (portfolio repo, articles/cross-service-signal/index.html)")
    ap.add_argument("--out", type=Path, required=True, help="output directory (index.html is written there)")
    args = ap.parse_args()
    page = build(args.base.read_text(encoding="utf-8"), (HERE / "article.md").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "index.html"
    target.write_text(page, encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
