# Data licenses

No dataset is committed to this repository. Download each one with `scripts/download/`.

| Dataset | License (check before use) | Notes |
| --- | --- | --- |
| T-ECD | CC BY-NC-SA 4.0 | Non-commercial, share-alike; derived data keeps the license |
| Criteo Uplift v2 | see Criteo AI Lab page | |
| Open Bandit Dataset | CC BY 4.0 | |
| KuaiRand | CC BY 4.0 | |
| Zvuk (Kaggle `alexxl/zvuk-dataset`) | CC BY-NC-SA 4.0 | Confirmed from the Kaggle page on 2026-11-29. Source domain of the E1.8 replication |
| MegaMarket (Kaggle `alexxl/megamarket`) | CC BY-NC-SA 4.0 | Confirmed from the Kaggle page on 2026-11-29. Target domain of the E1.8 replication |
| SBOL (`sbolpro_merged_final.pqt`) | to confirm | Source and license not yet recorded; not used in article 1 v1.0 |
| Hillstrom, X5, Lenta, KuaiRec | to confirm | |

## Zvuk and MegaMarket: intended use (2026-11-29)

Same use as T-ECD: personal, non-commercial research, which CC BY-NC-SA 4.0 allows. Cite
"From Variability to Stability: Advancing RecSys Benchmarking Practices" (KDD '24, arXiv 2402.09766).
The files were downloaded by hand from Kaggle into `data/raw/{zvuk,megamarket,sbol}/`; the zip hashes are in
`data/raw/replication_zips.sha256`. Raw data and derived tables are not committed or published, and any
derived data keeps the share-alike license.

## T-ECD: intended use (confirmed 2026-11-28)

The project's actual use is personal, non-commercial research. It is not used for any company's work.
That fits CC BY-NC-SA 4.0. The dataset card is recorded as `cc-by-nc-sa-4.0`. Cite T-ECD
(Liakhnovich et al., KDD '26, DOI 10.1145/3770855.3817588). Raw data and derived tables are not
committed or published. T-ECD is treated as a public benchmark with the sampling and perturbation
limits its authors describe.
