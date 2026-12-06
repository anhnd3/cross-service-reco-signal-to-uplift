# Cross-service recommendation: from signal to uplift

Independent, non-commercial research using public benchmarks. The series separates predictive signal, decision quality, causal incremental value and allocation. No employer systems or operational results are evaluated.

| Part | Scope | Implementation and evidence |
| --- | --- | --- |
| 01 Signal | First-adoption prediction | [Article](https://anhnd3.github.io/research-portfolio/articles/cross-service-signal/) · [adoption](src/csr/modules/adoption/) · [replication](src/csr/modules/replication/) · [configs](configs/experiments/a1/) · [core report](docs/results/a1_v1.0.md) · [provenance](docs/articles/01-signal/README.md) |
| 02 Decide | Decision quality and calibration | Planned; implementation scaffold only |
| 03 Cause | Incremental value of interventions | Planned |
| 04 Allocate | Coordination and constrained allocation | Planned |

## Data and reproducibility

See [data licenses](DATA_LICENSES.md), [protocols](docs/protocol/), [registrations](docs/prereg/) and [results](docs/results/). Core Article 1 results are frozen at tag `a1-v1.0`; subsequent extensions have their own registration and reports. No raw data or user-level predictions are redistributed. MIT applies to original code; third-party data and derived figures retain their applicable licenses.
