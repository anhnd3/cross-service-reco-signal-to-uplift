"""Build a single self-contained HTML page from article.md (figures embedded as base64 PNG).

Run from the repository root:

    uv run python docs/articles/01-signal/build_html.py

Output: docs/articles/01-signal/html/index.html (no external scripts, fonts or images).
Needs the `markdown` package (dev dependency group).

Hosting variant (a lean page that links the PNGs as figures/figN_*.png instead of embedding them):

    uv run python docs/articles/01-signal/build_html.py --linked --out /path/to/dir

writes <dir>/index.html as a body fragment (the Artifact host adds the document skeleton) and copies
the figures to <dir>/figures/. Same content as the standalone page; only the packaging differs.
"""

from __future__ import annotations

import argparse
import base64
import html
import shutil
import re
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "article.md"
OUT = HERE / "html" / "index.html"

AUTHOR = "Aiden Nguyen"
STATUS = "Technical companion — core results v1.0 (tag a1-v1.0)"
DATE = "2026-12-05"
KICKER = "Article 1 of 4"
LINKED_TITLE = "Cross-Service Signal"  # 2-4 word name for the hosted page
# The repository is public (checked on 2026-12-05 with an unauthenticated GitHub API call);
# set to None to omit the link if that changes.
CODE_URL = "https://github.com/anhnd3/cross-service-reco-signal-to-uplift"

CC_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
TECD_DOI = "https://doi.org/10.1145/3770855.3817588"
ZVUK_ARXIV = "https://arxiv.org/abs/2402.09766"

# Links added to references that carry no DOI/arXiv id in article.md (verified on 2026-12-05).
REF_LINKS = {
    "Ke, G.": "https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html",
    "Prokhorenkova, L.": "https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html",
    "Holm, S.": "https://www.jstor.org/stable/4615733",
}

CSS = """
:root{
  --bg:#fbfaf7; --fg:#1f2328; --muted:#5b6470; --accent:#0b5cad; --rule:#d9d6cc;
  --card:#ffffff; --th:#efece3; --code:#f1eee6; --band:#f4f1e8; --focus:#0b5cad;
  --fig-bg:#ffffff;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#14171b; --fg:#e4e6e9; --muted:#a3acb8; --accent:#7ab7ff; --rule:#333a43;
    --card:#1b1f24; --th:#242a31; --code:#222830; --band:#1b1f24; --focus:#7ab7ff;
    --fig-bg:#ffffff;
  }
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);
  font:1.0625rem/1.65 Charter,"Bitstream Charter","Sitka Text",Cambria,Georgia,"Times New Roman",serif;
  overflow-wrap:break-word}
a{color:var(--accent)}
a:focus-visible,summary:focus-visible,.table-wrap:focus-visible{outline:2px solid var(--focus);outline-offset:2px}
.skip{position:absolute;left:-999px}
.skip:focus{left:8px;top:8px;background:var(--card);padding:.4rem .7rem;z-index:10}
.layout{max-width:1180px;margin:0 auto;padding:0 16px;display:block}
header.title{max-width:70ch;margin:0 auto;padding:2.2rem 0 1rem}
.kicker{font:600 .8rem/1.2 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;letter-spacing:.08em;
  text-transform:uppercase;color:var(--muted);margin:0 0 .6rem}
header.title h1{font-size:clamp(1.55rem,4.6vw,2.2rem);line-height:1.2;margin:0 0 1rem}
.meta{font:.92rem/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--muted);margin:0}
.meta span+span::before{content:" \\00b7  "}
main{max-width:70ch;margin:0 auto;min-width:0}
h2,h3{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;line-height:1.25;scroll-margin-top:1rem}
h2{font-size:1.45rem;margin:2.4rem 0 .6rem;padding-top:1rem;border-top:1px solid var(--rule)}
h3{font-size:1.15rem;margin:1.8rem 0 .4rem}
h2 .permalink,h3 .permalink{margin-left:.4rem;text-decoration:none;opacity:0;font-weight:400;color:var(--muted)}
h2:hover .permalink,h3:hover .permalink,.permalink:focus{opacity:1}
@media (hover:none){h2 .permalink,h3 .permalink{opacity:.5}}
p,ul,ol{margin:0 0 1rem}
li{margin:.25rem 0}
code{font:.88em/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--code);
  padding:.08em .3em;border-radius:3px;overflow-wrap:anywhere}
.table-wrap{overflow-x:auto;margin:1rem 0 .4rem;border:1px solid var(--rule);border-radius:6px;
  background:var(--card);-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font:.88rem/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  font-variant-numeric:tabular-nums}
th,td{padding:.45rem .65rem;text-align:left;vertical-align:top;border-bottom:1px solid var(--rule)}
th{background:var(--th);font-weight:600;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}
tbody tr:nth-child(even) td{background:var(--band)}
td{min-width:7ch}
p.caption{font:.88rem/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--muted);margin:.1rem 0 1.4rem}
figure{margin:1.6rem 0}
.fig-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
td.num{white-space:nowrap}
@media (max-width:760px){figure img{min-width:720px}}
.swipe{display:none;font:.78rem system-ui,sans-serif;color:var(--muted);margin:.3rem 0 0}
@media (max-width:760px){.swipe{display:block}}
figure img{display:block;max-width:100%;height:auto;background:var(--fig-bg);border:1px solid var(--rule);
  border-radius:6px;padding:4px}
figcaption{font:.88rem/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--muted);margin-top:.5rem}
.abstract{background:var(--card);border:1px solid var(--rule);border-radius:6px;padding:.2rem 1rem;margin:0 0 1rem}
nav.toc{font:.9rem/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
nav.toc ul{list-style:none;margin:0;padding-left:0}
nav.toc ul ul{padding-left:1rem}
nav.toc li{margin:.3rem 0}
nav.toc a{text-decoration:none}
nav.toc a:hover{text-decoration:underline}
details.toc-top{max-width:70ch;margin:0 auto 1.2rem;border:1px solid var(--rule);border-radius:6px;background:var(--card);padding:.5rem 1rem}
details.toc-top summary{cursor:pointer;font:600 .95rem system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
aside.toc-side{display:none}
@media (min-width:1150px){
  details.toc-top{display:none}
  .layout{display:grid;grid-template-columns:minmax(0,220px) minmax(0,70ch);gap:3rem;justify-content:center}
  header.title{grid-column:1 / -1;width:100%}
  aside.toc-side{display:block;position:sticky;top:1.5rem;align-self:start;max-height:calc(100vh - 3rem);overflow:auto}
  main{margin:0}
}
footer{max-width:70ch;margin:3rem auto 3rem;min-width:0;padding:1.2rem 0 0;border-top:1px solid var(--rule);
  font:1.0625rem/1.55 Charter,Georgia,serif;color:var(--muted)}
footer h2{font-size:1rem;border:0;margin:0 0 .4rem;padding:0}
footer p{margin:0 0 .7rem;font:.88rem/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
@media (min-width:1150px){footer{grid-column:2;margin-left:0;margin-right:0;width:100%}}
@media print{
  :root{--bg:#fff;--fg:#000;--muted:#333;--accent:#000;--rule:#999;--card:#fff;--th:#eee;--code:#eee;--band:#fff}
  body{font-size:11pt}
  details.toc-top,aside.toc-side,.permalink,.skip{display:none !important}
  .layout{display:block}
  h2,h3{break-after:avoid}
  figure,.table-wrap,tr{break-inside:avoid}
  .table-wrap{overflow:visible}
  a{text-decoration:underline}
}
"""


# Linked (hosted) variant: the host contract wants the dark palette under the guarded media query
# and again under :root[data-theme="dark"], and a safe-area-aware side gutter.
DARK_VARS = (
    "--bg:#14171b; --fg:#e4e6e9; --muted:#a3acb8; --accent:#7ab7ff; --rule:#333a43;"
    "--card:#1b1f24; --th:#242a31; --code:#222830; --band:#1b1f24; --focus:#7ab7ff;"
    "--fig-bg:#ffffff; color-scheme:dark;"
)
LINKED_CSS = (
    CSS.replace(
        "@media (prefers-color-scheme: dark){\n  :root{",
        "@media (prefers-color-scheme: dark){\n  :root:not([data-theme=\"light\"]){color-scheme:dark;",
        1,
    )
    + ":root[data-theme=\"dark\"]{" + DARK_VARS + "}\n"
    + ".layout{padding-left:max(16px,env(safe-area-inset-left,0px));"
    "padding-right:max(16px,env(safe-area-inset-right,0px))}\n"
)


def inline_text(fragment: str) -> str:
    """Plain text of an HTML fragment (for alt text)."""
    txt = re.sub(r"<[^>]+>", "", fragment)
    return html.unescape(re.sub(r"\s+", " ", txt)).strip()


def embed(src: str, linked: bool = False) -> str:
    if linked:
        return src  # relative path, e.g. figures/fig1_ladder.png
    path = (SRC.parent / src).resolve()
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def figures_to_html(body: str, linked: bool = False) -> str:
    """<p><img ...></p> + <p><em>Fig N. ...</em></p>  ->  <figure> with figcaption and embedded PNG."""
    pat = re.compile(
        r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>\s*<p><em>(Fig \d+\..*?)</em></p>', re.DOTALL
    )

    def sub(m: re.Match) -> str:
        label, src, cap = m.group(1), m.group(2), m.group(3)
        uri = embed(src, linked)
        alt = f"{inline_text(cap)}"
        return (
            f'<figure id="{label.lower().replace(" ", "-")}">'
            f'<div class="fig-scroll" tabindex="0" role="region" aria-label="{label} (scrolls sideways on narrow screens)">'
            f'<img src="{uri}" alt="{html.escape(alt, quote=True)}" loading="lazy"></div>'
            f'<p class="swipe">Swipe sideways to see the whole figure.</p>'
            f"<figcaption>{cap}</figcaption></figure>"
        )

    out, n = pat.subn(sub, body)
    if n != 6:
        sys.exit(f"expected 6 figures, found {n}")
    return out


def tables_to_html(body: str) -> str:
    body = re.sub(r"<td>([^<]*\[[^<]*%[^<]*)</td>", r'<td class="num">\1</td>', body)
    body = re.sub(
        r"(<table>.*?</table>)",
        r'<div class="table-wrap" tabindex="0" role="region" aria-label="Table (scrolls sideways on narrow screens)">\1</div>',
        body,
        flags=re.DOTALL,
    )
    # table captions: <p><em>Table N. ...</em></p> directly after the wrapper
    body = re.sub(
        r"(</div>)\s*<p><em>(Table \d+\..*?)</em></p>",
        r'\1<p class="caption">\2</p>',
        body,
        flags=re.DOTALL,
    )
    return body


def link_references(body: str) -> str:
    start = body.find('id="references"')
    if start < 0:
        sys.exit("no References section")
    head, tail = body[:start], body[start:]

    def li(m: re.Match) -> str:
        item = m.group(1)
        item = re.sub(
            r"DOI (10\.\d{4,9}/[^\s<]+?)\.?(?=\s|<|$)",
            lambda d: f'DOI <a href="https://doi.org/{d.group(1)}">{d.group(1)}</a>',
            item,
        )
        item = re.sub(
            r"arXiv (\d{4}\.\d{4,5})",
            lambda a: f'arXiv <a href="https://arxiv.org/abs/{a.group(1)}">{a.group(1)}</a>',
            item,
        )
        for prefix, url in REF_LINKS.items():
            if item.startswith(prefix):
                item += f' <a href="{url}">[link]</a>'
        return f"<li>{item}</li>"

    tail = re.sub(r"<li>(.*?)</li>", li, tail, flags=re.DOTALL)
    return head + tail


def build(linked: bool = False) -> str:
    text = SRC.read_text(encoding="utf-8")
    lines = text.split("\n")
    if not lines[0].startswith("# "):
        sys.exit("article.md must start with an H1")
    title = lines[0][2:].strip()
    # drop the H1 and the author/status line (replaced by the header block)
    rest = "\n".join(lines[1:])
    rest = re.sub(r"^\s*Aiden Nguyen\..*?\n", "", rest, count=1)

    md = markdown.Markdown(
        extensions=["tables", "toc", "sane_lists"],
        extension_configs={
            "toc": {
                "permalink": "¶",
                "permalink_title": "Link to this section",
                "permalink_class": "permalink",
                "toc_depth": "2-3",
            }
        },
    )
    body = md.convert(rest)
    toc = md.toc  # <div class="toc"><ul>..
    toc = re.sub(r'<div class="toc">', "", toc, count=1)
    toc = re.sub(r"</div>\s*$", "", toc)

    body = figures_to_html(body, linked)
    body = tables_to_html(body)
    body = link_references(body)
    # wrap the abstract section
    body = re.sub(
        r'(<h2 id="abstract">.*?</h2>)(.*?)(?=<h2 )',
        r'\1<div class="abstract">\2</div>',
        body,
        count=1,
        flags=re.DOTALL,
    )

    code_p = f'<p>Code: <a href="{CODE_URL}">{CODE_URL}</a></p>' if CODE_URL else ""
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

    desc = "Does behaviour in other services predict a user's first adoption of a target service? A pre-registered landmarking study on T-ECD."
    inner = f"""<a class="skip" href="#main">Skip to the article</a>
<div class="layout">
<header class="title">
<p class="kicker">{KICKER}</p>
<h1>{html.escape(title)}</h1>
<p class="meta"><span>{AUTHOR}</span><span>{html.escape(STATUS)}</span><span><time datetime="{DATE}">{DATE}</time></span></p>
</header>
<details class="toc-top"><summary>Contents</summary><nav class="toc" aria-label="Contents">{toc}</nav></details>
<aside class="toc-side"><nav class="toc" aria-label="Contents">{toc}</nav></aside>
<main id="main">
{body}
</main>
{footer}
</div>
"""
    if linked:
        page = f"""<title>{LINKED_TITLE}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="author" content="{AUTHOR}">
<meta name="description" content="{html.escape(desc, quote=True)}">
<style>{LINKED_CSS}</style>
{inner}"""
    else:
        page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="author" content="{AUTHOR}">
<meta name="description" content="{html.escape(desc, quote=True)}">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
{inner}</body>
</html>
"""
    return page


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
