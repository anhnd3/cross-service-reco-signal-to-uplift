# Article 1 (Signal): draft v1

Status: **draft v1** of the first article of the series. It covers the core v1.0 results (locked test, registered at tag `a1-prereg`) plus the validation-only learner study X4, the sequence study X1 (reports `x1_val_report.md` and `x1_test_report.md`) and the payments study X5 (`x5_leak_diagnostic.md`, `x5_val_report.md`, `x5_test_report.md`; section 4.8). The plan says the article is published only at v1.1, with the extensions X1 to X3, so this draft is not for publication. X1 (sequence study) has run on val and test (section 4.6; two TabM seed-42 test cells for B1 and B2 were scored once after the run-id fix, see the addendum of `x1_test_report.md` and the Deviations of 06/12/2026), X5 (payments as a source block) has run on val and test (section 4.8), X2b and X3 are not done, and gap origin 1256 and the T-ECD Full holdout are unused (see section 6 of `article.md`).

Every number in `article.md` and in the figures is copied from a committed report under `docs/results/` (and the registration files); nothing was trained or re-run for the article. `tests/regression/test_a1_article.py` checks that each confidence interval written in the article is in a report, that the headline numbers match `tests/regression/a1.json`, and that every value plotted by `make_figures.py` is on the stated report row.

Files:

- `article.md`: the article.
- `make_figures.py`: figure script. The data are a hand-written dictionary with the source report and row of every value; no `artifacts/` file is read. Figure 6 is the ceiling reading of X4; the planned Pareto figure is not made (no committed report supports it).
- `build_html.py`: builds the single-file page `html/index.html` (figures embedded as base64, CSS inline, no external scripts) from `article.md`; run `uv run python docs/articles/01-signal/build_html.py` after any change to the article or the figures.
- `figures/`: PNG files at 150 dpi (`fig1_ladder`, `fig2_cohorts`, `fig3_transfer`, `fig4_controls`, `fig5_robustness`, `fig6_ceiling`).

Regenerate the figures from the repository root (matplotlib is in the project environment):

    POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 19 uv run python docs/articles/01-signal/make_figures.py

Check the numbers:

    uv run pytest tests/regression -p no:cacheprovider
