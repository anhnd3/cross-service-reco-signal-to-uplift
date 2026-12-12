# Article 1 — Signal (v1.2)

The public, edited article (v1.2) is [Cross-Service Signal: Predicting First Adoption](https://anhnd3.github.io/research-portfolio/articles/cross-service-signal/). This directory retains the technical companion and reproducibility material; it is not the canonical web publication.

Scope: core locked-test results at `a1-v1.0`, X4 (validation-only learner study), X1 (sequence study), X5 (payments), X6 (long lookback, reviews, receipts, pseudo-sectors, source lattice; registered at `a1-x6-prereg`, test read once). X2b, X3, gap origin 1256 and the T-ECD Full holdout are deferred, not completed results. X1 seed-42 deviations and X5 amendments remain recorded in the reports and preregistration files.

- [Adoption implementation](../../../src/csr/modules/adoption/)
- [Replication implementation](../../../src/csr/modules/replication/)
- [Article 1 experiment configurations](../../../configs/experiments/a1/)
- [Core synthesis](../../results/a1_v1.0.md)
- [Registration](../../prereg/a1_signal.md)
- [Regression checks](../../../tests/regression/test_a1_article.py)

`article.md` is the technical companion, `make_figures.py` reproduces the reported aggregate figures, and `build_html.py` renders a local technical-companion page. The canonical editorial version is maintained in the research portfolio. To check the numbers, run `uv run pytest tests/regression -p no:cacheprovider` from the repository root.
