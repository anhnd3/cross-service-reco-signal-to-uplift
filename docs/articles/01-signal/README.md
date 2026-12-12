# Article 1 (Signal): draft v1.2

Status: **draft v1.2** of the first article of the series. It covers the core v1.0 results (locked test, registered at tag `a1-prereg`) plus the validation-only learner study X4, the sequence study X1, the payments study X5 and, new in v1.2, the long-lookback study X6 (registered at tag `a1-x6-prereg`; reports `x6_val_report.md`, `x6_test_report.md`, `x6_e0a_audit.md`, `x6_leak_diagnostic.md`). v1.1 is the version published on the portfolio site. v1.2 is a draft for review and is not published: the core claim (+10.5% [+6.4%, +15.2%] with 60-day windows) is unchanged, and X6 qualifies it (with a long lookback on both sides the A1 test gain is +3.8% [-1.0%, +8.8%], inconclusive; the label-censoring check on the core gives +11.9% [+7.0%, +17.5%] on users with no retail order before day 1082). X2b and X3 are not done, and gap origin 1256 and the T-ECD Full holdout are unused.

There are two texts:

- `article.md`: the portfolio article (kicker, central question, evidence boundary, evidence at a glance, in brief, foundations primer, numbered sections 01 to 11, a "What changed in v1.2" note, status and provenance, numbered references). About 7,000 words of prose with 14 figures (7 animated) and 16 tables.
- `technical_report.md`: the full paper-format report (abstract, methods, all results, limitations, reproducibility). It keeps every table and caveat that the article condenses.

Every number in both texts and in the figures is copied from a committed report under `docs/results/` (and the registration files); nothing was trained or re-run for the article. `tests/regression/test_a1_article.py` checks, on **both** texts, that each confidence interval written is in a report, that the headline numbers match `tests/regression/a1.json`, and that no interval containing 0 sits beside an effect word. It also checks that every value plotted by `make_figures.py` and drawn by `anim_figures.py` is on the stated report row, and that the design numbers drawn in the calendar and landmarking figures are in the registration text.

Files:

- `article.md`, `technical_report.md`: the texts.
- `make_figures.py`: static figures (PNG). The data are a hand-written dictionary with the source report and row of every value; no `artifacts/` file is read.
- `anim_figures.py`: the seven animated explanatory figures (inline SVG or HTML, CSS animation and a little vanilla JS, no external script or font). All animations stop under `prefers-reduced-motion` and every figure is complete at rest. Users, tokens and bootstrap dots are illustrative and labelled as such.
- `build_html.py`: builds the page `html/index.html` from `article.md` (front matter, block fences, numbered sections, figure and table captions, linked citations). `--linked --out DIR` builds the lean variant for hosting.
- `figures/`: PNG files at 150 dpi (`fig1_ladder`, `fig2_cohorts`, `fig3_transfer`, `fig4_controls`, `fig5_robustness`, `fig6_ceiling`, and new in v1.2 `fig7_longlookback`, the X6 forest plot of r_L).
- `html/index.html`: the standalone page (CSS, JS and PNGs inline).
- `make_portfolio_page.py` and `portfolio/index.html`: the page for the portfolio site. The published v1.1 page is **not** the output of `build_html.py` (it has its own hero, product overview, research brief, status text and fuller references), so v1.2 for the site is made from the published v1.1 HTML plus the X6 additions rendered from `article.md`, with every edit asserted to match exactly once. It needs the published page as `--base`; see the docstring of the script. `portfolio/index.html` is the draft for review and has not been published.

Regenerate from the repository root:

    POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 19 uv run python docs/articles/01-signal/make_figures.py
    nice -n 19 .venv/bin/python docs/articles/01-signal/build_html.py
    nice -n 19 .venv/bin/python docs/articles/01-signal/build_html.py --linked --out /path/to/dir

Check the numbers:

    OMP_NUM_THREADS=6 nice -n 19 uv run pytest tests/regression -p no:cacheprovider -q
