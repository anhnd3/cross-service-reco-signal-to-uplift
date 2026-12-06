# Article 1 (Signal): draft v1

Status: **draft v1** of the first article of the series. It covers the core v1.0 results (locked test, registered at tag `a1-prereg`) plus the validation-only learner study X4, the sequence study X1 and the payments study X5. The plan says the article is published only at v1.1, with the extensions X1 to X3, so this draft is not for publication. X2b and X3 are not done, and gap origin 1256 and the T-ECD Full holdout are unused.

There are two texts:

- `article.md`: the portfolio article (kicker, central question, evidence boundary, evidence at a glance, in brief, foundations primer, numbered sections 01 to 10, status and provenance, numbered references). About 6,000 words of prose with 13 figures (7 animated) and 10 tables.
- `technical_report.md`: the full paper-format report (abstract, methods, all results, limitations, reproducibility). It keeps every table and caveat that the article condenses.

Every number in both texts and in the figures is copied from a committed report under `docs/results/` (and the registration files); nothing was trained or re-run for the article. `tests/regression/test_a1_article.py` checks, on **both** texts, that each confidence interval written is in a report, that the headline numbers match `tests/regression/a1.json`, and that no interval containing 0 sits beside an effect word. It also checks that every value plotted by `make_figures.py` and drawn by `anim_figures.py` is on the stated report row, and that the design numbers drawn in the calendar and landmarking figures are in the registration text.

Files:

- `article.md`, `technical_report.md`: the texts.
- `make_figures.py`: static figures (PNG). The data are a hand-written dictionary with the source report and row of every value; no `artifacts/` file is read.
- `anim_figures.py`: the seven animated explanatory figures (inline SVG or HTML, CSS animation and a little vanilla JS, no external script or font). All animations stop under `prefers-reduced-motion` and every figure is complete at rest. Users, tokens and bootstrap dots are illustrative and labelled as such.
- `build_html.py`: builds the page `html/index.html` from `article.md` (front matter, block fences, numbered sections, figure and table captions, linked citations). `--linked --out DIR` builds the lean variant for hosting.
- `figures/`: PNG files at 150 dpi (`fig1_ladder`, `fig2_cohorts`, `fig3_transfer`, `fig4_controls`, `fig5_robustness`, `fig6_ceiling`).
- `html/index.html`: the standalone page (CSS, JS and PNGs inline).

Regenerate from the repository root:

    POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 19 uv run python docs/articles/01-signal/make_figures.py
    nice -n 19 .venv/bin/python docs/articles/01-signal/build_html.py
    nice -n 19 .venv/bin/python docs/articles/01-signal/build_html.py --linked --out /path/to/dir

Check the numbers:

    OMP_NUM_THREADS=6 nice -n 19 uv run pytest tests/regression -p no:cacheprovider -q
