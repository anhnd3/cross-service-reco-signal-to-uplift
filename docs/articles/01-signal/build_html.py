"""Build the portfolio-style page of Article 1 from article.md.

Run from the repository root:

    nice -n 19 .venv/bin/python docs/articles/01-signal/build_html.py

Output: docs/articles/01-signal/html/index.html (one self-contained file: CSS and JS inline, PNG figures as base64,
no external script, font or image). Needs the `markdown` package (dev dependency group).

Hosting variant (a lean page that links the PNGs as figures/figN_*.png instead of embedding them):

    nice -n 19 .venv/bin/python docs/articles/01-signal/build_html.py --linked --out /path/to/dir

writes <dir>/index.html as a body fragment (the Artifact host adds the document skeleton) and copies the figures to
<dir>/figures/. Same content as the standalone page; only the packaging differs.

article.md is plain Markdown plus a few block fences, all handled here:

    ---                         front matter: kicker, title, subtitle, deck, author, status
    ::: central                 first paragraph = the question, the rest = the short answer
    ::: boundary <label>        evidence boundary
    ::: kpi <label>             lines "value | label | note"
    ::: brief <label>           "In brief" bullets
    ::: callout <label>         tinted callout
    ::: takeaways               "**What worked**" and "**What still falls short**" lists, side by side
    ::: status                  status and provenance
    ![anim:NAME](anim:NAME)     animated figure from anim_figures.py, followed by *Figure NN. caption*
    ![figN](figures/x.png)      PNG figure, followed by *Figure NN. caption*
"""

from __future__ import annotations

import argparse
import base64
import html
import importlib.util
import re
import shutil
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "article.md"
OUT = HERE / "html" / "index.html"

AUTHOR = "Aiden Nguyen"
STATUS = "Technical companion — core results v1.0 (tag a1-v1.0), extension X6 (v1.2)"
DATE = "2026-12-12"
KICKER = "Article 1 of 4"
LINKED_TITLE = "Cross-Service Signal"  # 2-4 word name for the hosted page
CODE_URL = "https://github.com/anhnd3/cross-service-reco-signal-to-uplift"
CC_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
TECD_DOI = "https://doi.org/10.1145/3770855.3817588"
ZVUK_ARXIV = "https://arxiv.org/abs/2402.09766"
N_PNG, N_ANIM = 7, 7

REF_LINKS = {  # references that carry no DOI or arXiv id in article.md
    "Ke, G.": "https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html",
    "Prokhorenkova, L.": "https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html",
    "Holm, S.": "https://www.jstor.org/stable/4615733",
    "Allison, P. D.": "https://statisticalhorizons.com/wp-content/uploads/Allison.SM82.pdf",
}


def _anim():
    spec = importlib.util.spec_from_file_location("anim_figures", HERE / "anim_figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["anim_figures"] = mod
    spec.loader.exec_module(mod)
    return mod


ANIM = _anim()

CSS = r"""
/* Layout: one reading column with a sticky contents rail; wide figures and tables scroll inside their own box */
:root{
  --bg:#f6f7f9; --fg:#18202b; --muted:#566170; --rule:#d8dde4; --card:#ffffff; --soft:#e6eef9;
  --accent:#1f5fa8; --th:#eceff3; --code:#eceff3;
  --c-blue:#1f5fa8; --c-blue-soft:#dce8f6; --c-amber:#a86400; --c-amber-soft:#f6e8cf;
  --c-green:#1b7a57; --c-green-soft:#d8eee4; --c-violet:#7048a8; --c-violet-soft:#e8def5;
  --c-red:#b23a2e; --c-red-soft:#f6dedb; --c-grey:#6b7480; --c-grey-soft:#e5e8ec;
  --ok:#1b7a57; --warn:#a86400;
  --font-ui:"Inter",system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --font-body:"Source Serif 4",Charter,"Iowan Old Style","Sitka Text",Cambria,Georgia,serif;
  --font-mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#11161d; --fg:#e4e8ee; --muted:#9ba6b5; --rule:#2b3441; --card:#171e27; --soft:#1d2c44;
    --accent:#80b3f2; --th:#202833; --code:#202833;
    --c-blue:#80b3f2; --c-blue-soft:#1d2c44; --c-amber:#e8ab4c; --c-amber-soft:#3a2d16;
    --c-green:#62c49c; --c-green-soft:#173126; --c-violet:#b99ce8; --c-violet-soft:#2c2342;
    --c-red:#ee8d82; --c-red-soft:#3e2220; --c-grey:#9aa4b2; --c-grey-soft:#242c37;
    --ok:#62c49c; --warn:#e8ab4c; color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#11161d; --fg:#e4e8ee; --muted:#9ba6b5; --rule:#2b3441; --card:#171e27; --soft:#1d2c44;
  --accent:#80b3f2; --th:#202833; --code:#202833;
  --c-blue:#80b3f2; --c-blue-soft:#1d2c44; --c-amber:#e8ab4c; --c-amber-soft:#3a2d16;
  --c-green:#62c49c; --c-green-soft:#173126; --c-violet:#b99ce8; --c-violet-soft:#2c2342;
  --c-red:#ee8d82; --c-red-soft:#3e2220; --c-grey:#9aa4b2; --c-grey-soft:#242c37;
  --ok:#62c49c; --warn:#e8ab4c; color-scheme:dark;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
@media (prefers-reduced-motion: reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--fg);font:1.0625rem/1.68 var(--font-body);overflow-wrap:break-word}
a{color:var(--accent);text-underline-offset:2px}
a:focus-visible,summary:focus-visible,button:focus-visible,.fig-scroll:focus-visible,.table-wrap:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:3px}
.skip{position:absolute;left:-999px}
.skip:focus{left:8px;top:8px;background:var(--card);padding:.4rem .7rem;z-index:10}
.layout{max-width:1180px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:0 2rem;display:block}
header.title{max-width:74ch;margin:0 auto;padding:2.4rem 0 1.2rem}
.kicker{display:flex;flex-wrap:wrap;gap:.2rem .7rem;font:600 .74rem/1.3 var(--font-ui);letter-spacing:.09em;text-transform:uppercase;color:var(--accent);margin:0 0 .9rem}
.kicker span+span::before{content:"/";margin-right:.7rem;color:var(--muted)}
header.title h1{font:700 clamp(2rem,6vw,3.1rem)/1.08 var(--font-ui);letter-spacing:-.02em;margin:0 0 .8rem;text-wrap:balance}
header.title h1 em{display:block;font-style:italic;font-weight:500;color:var(--accent);font-size:.62em;letter-spacing:-.01em;margin-top:.35rem}
.deck{font:1.18rem/1.5 var(--font-body);color:var(--muted);margin:0 0 1rem;max-width:64ch}
.meta{font:.88rem/1.5 var(--font-ui);color:var(--muted);margin:0}
.meta span+span::before{content:"\00b7";margin:0 .5rem}
main{max-width:74ch;margin:0 auto;min-width:0}
.blk-label{font:700 .72rem/1.2 var(--font-ui);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin:0 0 .6rem}
section.blk{margin:1.6rem 0}
h2,h3{font-family:var(--font-ui);line-height:1.22;scroll-margin-top:1rem;text-wrap:balance}
h2{font-size:1.65rem;font-weight:700;letter-spacing:-.01em;margin:3.2rem 0 .8rem;padding-top:1.1rem;border-top:1px solid var(--rule);display:flex;gap:.9rem;align-items:baseline}
h2 .sec-num{font:600 .95rem/1 var(--font-mono);color:var(--accent);flex:none;padding-top:.15rem}
h3{font-size:1.15rem;font-weight:650;margin:2rem 0 .5rem}
p,ul,ol{margin:0 0 1rem}
li{margin:.3rem 0}
li::marker{color:var(--muted)}
code{font:.86em/1.4 var(--font-mono);background:var(--code);padding:.08em .3em;border-radius:3px;overflow-wrap:anywhere}
strong{font-weight:650}
a.cite{text-decoration:none;font:.8em var(--font-ui);white-space:nowrap}
a.cite:hover{text-decoration:underline}

/* header blocks */
.central{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:1.2rem 1.4rem;margin:1rem 0}
.central h2{display:block;border:0;margin:0 0 .6rem;padding:0;font-size:clamp(1.3rem,3.6vw,1.7rem)}
.central p:last-child{margin-bottom:0}
.boundary{background:var(--c-amber-soft);border-radius:10px;padding:1rem 1.3rem;margin:1rem 0}
.boundary p:last-child{margin-bottom:0}
.boundary .blk-label{color:var(--warn)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(11.5rem,1fr));gap:.7rem}
.kpi{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:.85rem 1rem;display:flex;flex-direction:column;gap:.2rem;min-width:0}
.kpi .kv{font:700 1.85rem/1.1 var(--font-ui);letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.kpi .kl{font:600 .84rem/1.3 var(--font-ui)}
.kpi .kn{font:.8rem/1.4 var(--font-ui);color:var(--muted);font-variant-numeric:tabular-nums}
.brief ul{padding-left:1.2rem}
.callout{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:1rem 1.3rem;margin:1.4rem 0}
.callout p:last-child{margin-bottom:0}
.callout.readout .blk-label,.callout .blk-label{color:var(--accent)}
.takeaways{display:grid;grid-template-columns:repeat(auto-fit,minmax(18rem,1fr));gap:1rem;margin:1rem 0 1.6rem}
.tk{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:1rem 1.2rem;min-width:0}
.tk h3{margin:0 0 .6rem;font-size:.78rem;text-transform:uppercase;letter-spacing:.1em}
.tk.ok h3{color:var(--ok)}
.tk.warn h3{color:var(--warn)}
.tk ol{padding-left:1.3rem;margin:0}
.status{border-top:1px solid var(--rule);padding-top:.8rem;color:var(--muted);font:.92rem/1.6 var(--font-ui)}

/* tables and figures */
.table-wrap{overflow-x:auto;margin:1rem 0 .4rem;border:1px solid var(--rule);border-radius:8px;background:var(--card);-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font:.86rem/1.45 var(--font-ui);font-variant-numeric:tabular-nums}
th,td{padding:.5rem .7rem;text-align:left;vertical-align:top;border-bottom:1px solid var(--rule)}
th{background:var(--th);font-weight:600;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}
td{min-width:7ch}
td.num{white-space:nowrap}
p.caption,figcaption{font:.86rem/1.5 var(--font-ui);color:var(--muted);margin:.5rem 0 1.5rem}
p.caption b,figcaption b{color:var(--fg);letter-spacing:.02em}
figure{margin:1.8rem 0}
figure.wide{margin-left:0;margin-right:0}
.fig-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.fig-box{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:.9rem}
figure img{display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--rule);border-radius:8px;padding:4px}
@media (max-width:760px){figure img{min-width:720px}}
.swipe{display:none;font:.76rem var(--font-ui);color:var(--muted);margin:.3rem 0 0}
@media (max-width:760px){.swipe{display:block}}

/* contents rail */
nav.toc{font:.88rem/1.4 var(--font-ui)}
nav.toc ol{list-style:none;margin:0;padding:0}
nav.toc li{margin:.15rem 0}
nav.toc a{display:flex;gap:.6rem;text-decoration:none;color:var(--muted);padding:.25rem .5rem;border-left:2px solid var(--rule)}
nav.toc a:hover{color:var(--fg);border-left-color:var(--accent)}
nav.toc a span.n{font-family:var(--font-mono);font-size:.78rem;color:var(--accent);flex:none;min-width:1.5rem}
details.toc-top{max-width:74ch;margin:0 auto 1.2rem;border:1px solid var(--rule);border-radius:8px;background:var(--card);padding:.5rem 1rem}
details.toc-top summary{cursor:pointer;font:600 .95rem var(--font-ui)}
aside.toc-side{display:none}
@media (min-width:1150px){
  details.toc-top{display:none}
  .layout{display:grid;grid-template-columns:minmax(0,230px) minmax(0,74ch);gap:3rem;justify-content:center}
  header.title{grid-column:1 / -1;width:100%;max-width:none;margin:0}
  aside.toc-side{display:block;position:sticky;top:1.5rem;align-self:start;max-height:calc(100vh - 3rem);overflow:auto}
  main{margin:0}
}
footer{max-width:74ch;margin:3rem auto 2rem;min-width:0;padding:1.2rem 0 0;border-top:1px solid var(--rule);color:var(--muted)}
footer h2{font-size:1rem;border:0;margin:0 0 .4rem;padding:0;display:block}
footer p{margin:0 0 .7rem;font:.86rem/1.55 var(--font-ui)}
@media (min-width:1150px){footer{grid-column:2;margin-left:0;margin-right:0;width:100%}}
ol.refs{font:.88rem/1.55 var(--font-ui);padding-left:2.2rem}
ol.refs li{margin:.35rem 0;padding-left:.2rem}
@media print{
  :root{--bg:#fff;--fg:#000;--muted:#333;--accent:#000;--rule:#999;--card:#fff;--th:#eee;--code:#eee}
  body{font-size:11pt}
  details.toc-top,aside.toc-side,.skip,.a-controls{display:none !important}
  .layout{display:block}
  h2,h3{break-after:avoid}
  figure,.table-wrap,tr{break-inside:avoid}
  .table-wrap,.fig-scroll{overflow:visible}
  a{text-decoration:underline}
}
""" + ANIM.CSS


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def esc(s: str) -> str:
    return html.escape(s, quote=True)


def inline_text(fragment: str) -> str:
    txt = re.sub(r"<[^>]+>", "", fragment)
    return html.unescape(re.sub(r"\s+", " ", txt)).strip()


def md_html(text: str) -> str:
    return markdown.markdown(text.strip(), extensions=["tables", "sane_lists"])


def slugify(value: str, sep: str = "-") -> str:
    value = re.sub(r"^\d+\s+", "", value.strip().lower())
    words = re.findall(r"[a-z0-9]+", value)[:5]
    return sep.join(words) or "section"


def parse_front(text: str) -> tuple[dict, str]:
    m = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if not m:
        sys.exit("article.md needs a front matter block")
    meta = {}
    for line in m.group(1).split("\n"):
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def split_blocks(body: str) -> tuple[str, dict[str, str]]:
    """Replace ::: fences by placeholder paragraphs; return the new text and the rendered HTML per placeholder."""
    out: list[str] = []
    store: dict[str, str] = {}
    lines = body.split("\n")
    i = 0
    n = 0
    while i < len(lines):
        m = re.match(r"^:::\s*(\w+)\s*(.*)$", lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        kind, arg = m.group(1), m.group(2).strip()
        j = i + 1
        while j < len(lines) and lines[j].strip() != ":::":
            j += 1
        inner = "\n".join(lines[i + 1:j])
        key = f"@@BLOCK{n}@@"
        store[key] = render_block(kind, arg, inner)
        n += 1
        out.extend(["", key, ""])
        i = j + 1
    return "\n".join(out), store


def render_block(kind: str, arg: str, inner: str) -> str:
    if kind == "central":
        paras = [p for p in re.split(r"\n\s*\n", inner.strip()) if p.strip()]
        return (
            '<section class="central" id="central-question"><p class="blk-label">Central question</p>'
            f"<h2>{esc(paras[0].strip())}</h2>{md_html(chr(10).join(paras[1:]))}</section>"
        )
    if kind == "boundary":
        return f'<section class="boundary" id="evidence-boundary"><p class="blk-label">{esc(arg or "Evidence boundary")}</p>{md_html(inner)}</section>'
    if kind == "kpi":
        cards = []
        for line in inner.strip().split("\n"):
            v, lab, note = [x.strip() for x in line.split("|", 2)]
            cards.append(f'<div class="kpi"><span class="kv">{esc(v)}</span><span class="kl">{esc(lab)}</span><span class="kn">{esc(note)}</span></div>')
        return f'<section class="blk" id="evidence-at-a-glance"><p class="blk-label">{esc(arg)}</p><div class="kpis">{"".join(cards)}</div></section>'
    if kind == "brief":
        return f'<section class="blk brief" id="in-brief"><p class="blk-label">{esc(arg)}</p>{md_html(inner)}</section>'
    if kind == "callout":
        return f'<aside class="callout"><p class="blk-label">{esc(arg)}</p>{md_html(inner)}</aside>'
    if kind == "takeaways":
        parts = re.split(r"^\*\*(.+?)\*\*\s*$", inner.strip(), flags=re.MULTILINE)
        # parts: ['', title1, body1, title2, body2]
        cols = []
        for k in range(1, len(parts), 2):
            title, body = parts[k], parts[k + 1]
            cls = "ok" if "worked" in title.lower() else "warn"
            cols.append(f'<div class="tk {cls}"><h3>{esc(title)}</h3>{md_html(body)}</div>')
        return f'<div class="takeaways">{"".join(cols)}</div>'
    if kind == "status":
        return f'<div class="status">{md_html(inner)}</div>'
    sys.exit(f"unknown block ::: {kind}")


def embed_png(src: str, linked: bool) -> str:
    if linked:
        return src
    path = (SRC.parent / src).resolve()
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def figures_to_html(body: str, linked: bool) -> str:
    pat = re.compile(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>\s*<p><em>Figure (\d+)\.(.*?)</em></p>', re.DOTALL)
    counts = {"anim": 0, "png": 0}

    def sub(m: re.Match) -> str:
        alt, src, num, cap = m.group(1), m.group(2), int(m.group(3)), m.group(4).strip()
        fid = f"figure-{num:02d}"
        label = f"Figure {num:02d}"
        caption = f"<figcaption><b>{label}.</b> {cap}</figcaption>"
        if src.startswith("anim:"):
            name = src[5:]
            if name not in ANIM.FIGURES:
                sys.exit(f"unknown animated figure {name}")
            counts["anim"] += 1
            return f'<figure id="{fid}" class="wide"><div class="fig-box">{ANIM.FIGURES[name]()}</div>{caption}</figure>'
        counts["png"] += 1
        uri = embed_png(src, linked)
        text_alt = f"{label}. {inline_text(cap)}"
        return (
            f'<figure id="{fid}"><div class="fig-scroll" tabindex="0" role="region" aria-label="{label} (scrolls sideways on narrow screens)">'
            f'<img src="{uri}" alt="{esc(text_alt)}" loading="lazy"></div><p class="swipe">Swipe sideways to see the whole figure.</p>{caption}</figure>'
        )

    out = pat.sub(sub, body)
    if counts != {"anim": N_ANIM, "png": N_PNG}:
        sys.exit(f"expected {N_ANIM} animated and {N_PNG} PNG figures, found {counts}")
    return out


def tables_to_html(body: str) -> str:
    body = re.sub(r"<td>([^<]*\[[^<]*%[^<]*)</td>", r'<td class="num">\1</td>', body)
    body = re.sub(
        r"(<table>.*?</table>)",
        r'<div class="table-wrap" tabindex="0" role="region" aria-label="Table (scrolls sideways on narrow screens)">\1</div>',
        body,
        flags=re.DOTALL,
    )
    return re.sub(
        r"(</div>)\s*<p><em>Table (\d+)\.(.*?)</em></p>",
        lambda m: f'{m.group(1)}<p class="caption"><b>Table {int(m.group(2)):02d}.</b> {m.group(3).strip()}</p>',
        body,
        flags=re.DOTALL,
    )


def link_citations(body: str, n_refs: int) -> str:
    def sub(m: re.Match) -> str:
        nums = [int(x) for x in m.group(1).split(",")]
        for x in nums:
            if not 1 <= x <= n_refs:
                sys.exit(f"citation [{x}] has no reference")
        links = ", ".join(f'<a class="cite" href="#ref-{x}" title="Reference {x}">{x}</a>' for x in nums)
        return f"[{links}]"

    return re.sub(r"\[(\d+(?:,\s*\d+)*)\]", sub, body)


def build_references(body: str) -> tuple[str, int]:
    start = body.find('id="references"')
    if start < 0:
        sys.exit("no References section")
    head, tail = body[:start], body[start:]
    n = 0

    def li(m: re.Match) -> str:
        nonlocal n
        n += 1
        item = m.group(1)
        item = re.sub(
            r"DOI (10\.\d{4,9}/[^\s<]+?)\.?(?=\s|<|$)",
            lambda d: f'DOI <a href="https://doi.org/{d.group(1)}">{d.group(1)}</a>',
            item,
        )
        item = re.sub(r"arXiv (\d{4}\.\d{4,5})", lambda a: f'arXiv <a href="https://arxiv.org/abs/{a.group(1)}">{a.group(1)}</a>', item)
        item = item.replace("github.com/perseus2026/perseus", '<a href="https://github.com/perseus2026/perseus">github.com/perseus2026/perseus</a>')
        for prefix, url in REF_LINKS.items():
            if item.startswith(prefix):
                item += f' <a href="{url}">[link]</a>'
        return f'<li id="ref-{n}">{item}</li>'

    tail = re.sub(r"<li>(.*?)</li>", li, tail, flags=re.DOTALL)
    tail = tail.replace("<ol>", '<ol class="refs">', 1)
    return head + tail, n


def toc_html(tokens: list[dict]) -> str:
    items = []
    for t in tokens:
        if t["level"] != 2:
            continue
        name = html.unescape(t["name"])
        m = re.match(r"^(\d{2})\s+(.*)$", name)
        num, text = (m.group(1), m.group(2)) if m else ("", name)
        items.append(f'<li><a href="#{t["id"]}"><span class="n">{num}</span><span>{esc(text)}</span></a></li>')
    return f'<ol>{"".join(items)}</ol>'


def section_numbers(body: str) -> str:
    def sub(m: re.Match) -> str:
        hid, inner = m.group(1), m.group(2)
        n = re.match(r"^(\d{2})\s+(.*)$", inner, re.DOTALL)
        if n:
            return f'<h2 id="{hid}"><span class="sec-num">{n.group(1)}</span><span>{n.group(2)}</span></h2>'
        return m.group(0)

    return re.sub(r'<h2 id="([^"]+)">(.*?)</h2>', sub, body, flags=re.DOTALL)


# ----------------------------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------------------------
def build(linked: bool = False) -> str:
    meta, rest = parse_front(SRC.read_text(encoding="utf-8"))
    rest, store = split_blocks(rest)
    md = markdown.Markdown(
        extensions=["tables", "toc", "sane_lists"],
        extension_configs={"toc": {"slugify": slugify, "toc_depth": "2-3"}},
    )
    body = md.convert(rest)
    for key, htm in store.items():
        body = body.replace(f"<p>{key}</p>", htm)
        if key in body:
            sys.exit(f"block placeholder {key} not replaced")
    body = figures_to_html(body, linked)
    body = tables_to_html(body)
    body, n_refs = build_references(body)
    head, _, refs_part = body.partition('<h2 id="references">')
    head = link_citations(head, n_refs)
    body = head + '<h2 id="references">' + refs_part
    body = section_numbers(body)
    toc = toc_html(md.toc_tokens)

    kicker = "".join(f"<span>{esc(p.strip())}</span>" for p in meta["kicker"].split("·"))
    code_p = f'<p>Code and reports: <a href="{CODE_URL}">{CODE_URL}</a></p>' if CODE_URL else ""
    footer = f"""
<footer>
<h2>Data attribution and licence</h2>
<p>This work uses <strong>T-ECD</strong> (Liakhnovich et al., KDD '26,
<a href="{TECD_DOI}">DOI 10.1145/3770855.3817588</a>), licensed under
<a href="{CC_URL}">CC BY-NC-SA 4.0</a>, and the <strong>Zvuk</strong> and <strong>MegaMarket</strong> datasets
(Shevchenko et al., KDD '24, <a href="{ZVUK_ARXIV}">arXiv 2402.09766</a>), also licensed under CC BY-NC-SA 4.0.
The figures and tables on this page are derived from these datasets (model scores and aggregate statistics; no raw data
is redistributed) and are shared under <a href="{CC_URL}">CC BY-NC-SA 4.0</a>: attribution required,
non-commercial use only, share-alike. They come from personal, non-commercial research.</p>
{code_p}
</footer>"""
    desc = meta["deck"]
    inner = f"""<a class="skip" href="#main">Skip to the article</a>
<div class="layout">
<header class="title">
<p class="kicker">{kicker}</p>
<h1>{esc(meta["title"])} <em>{esc(meta["subtitle"])}</em></h1>
<p class="deck">{esc(meta["deck"])}</p>
<p class="meta"><span>{esc(meta["author"])}</span><span>{esc(meta["status"])}</span><span><time datetime="{DATE}">{DATE}</time></span></p>
</header>
<details class="toc-top"><summary>Contents</summary><nav class="toc" aria-label="Contents">{toc}</nav></details>
<aside class="toc-side"><nav class="toc" aria-label="Contents">{toc}</nav></aside>
<main id="main">
{body}
</main>
{footer}
</div>
<script>{ANIM.JS}</script>
"""
    if linked:
        return f"""<title>{LINKED_TITLE}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="author" content="{esc(AUTHOR)}">
<meta name="description" content="{esc(desc)}">
<style>{CSS}</style>
{inner}"""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="author" content="{esc(AUTHOR)}">
<meta name="description" content="{esc(desc)}">
<title>{esc(meta["title"])}: {esc(meta["subtitle"])}</title>
<style>{CSS}</style>
</head>
<body>
{inner}</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--linked", action="store_true", help="lean page that links figures/*.png (for hosting)")
    ap.add_argument("--out", type=Path, help="output directory for --linked (index.html and figures/)")
    args = ap.parse_args()
    if not args.linked:
        page = build()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(page, encoding="utf-8")
        print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")
        return
    if args.out is None:
        sys.exit("--linked needs --out DIR")
    page = build(linked=True)
    fig_out = args.out / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)
    for png in sorted((HERE / "figures").glob("*.png")):
        shutil.copy2(png, fig_out / png.name)
    target = args.out / "index.html"
    target.write_text(page, encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size / 1e3:.0f} kB) and {len(list(fig_out.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
