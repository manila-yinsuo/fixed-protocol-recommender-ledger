# Fixed-Protocol Recommender Evaluation Ledger

This manifest-locked release candidate contains the code, fixed configurations, aggregate result tables, ledger validator, and data-acquisition instructions for the associated PeerJ Computer Science manuscript.

The study uses four local baselines (Popularity, ItemKNN, BPR-MF, and LightGCN), three split protocols, three seeds, train-catalog full ranking, and fixed tie handling. It evaluates two capped primary samples and one supplementary Amazon category. The reported conclusions are conditional on these samples, configurations, implementations, and local CPU environment.

## Release status

- Prepared for the proposed `v0.2.0` release from local source lock `f68c0dbc8da58fbedcbda178e5a4e8049b63b746`; no public `v0.2.0` tag, Zenodo record, or DOI existed at the 2026-08-24 audit cutoff.
- It starts from the already published `v0.1.0` material and adds the PeerJ manuscript's ledger, schema, validator, and validator fixtures.
- Public repository target: <https://github.com/manila-yinsuo/fixed-protocol-recommender-ledger>
- No raw dataset or per-user result file is included.
- Source code is provided under the MIT License. Dataset and dependency terms remain separate; see `DATA.md`.
- See `SOURCE-SNAPSHOT.md`, `REPRODUCIBILITY-NOTES.md`, and `RELEASE-AUDIT.md` before publishing.

## Contents

- `src/recsys_smoke/`: dataset loading, filtering, splits, models, metrics, and execution pipeline.
- `configs/`: the seven formal-v1, 10-epoch, and all-user configurations used by the paper.
- `scripts/`: experiment, summary, sensitivity, uncertainty, and popularity-regime entry points.
- `tests/self_check.py`: synthetic-data checks that require no external dataset.
- `results/tables/`: aggregate CSV and Markdown tables used to audit the reported results.
- `ledger/`: the frozen current-study ledger, schema, standard-library validator, and passing/failing fixtures.
- `DATA.md`: source URLs, expected paths, hashes, and redistribution boundaries.

## Environment

The reference environment is Python 3.11.15. Create an isolated environment and install the recorded package versions:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-current.txt
```

Exact versions may not be available on every platform. If substitutions are necessary, record them; PyTorch, BLAS, operating-system, and hardware differences can affect final floating-point digits and wall-clock times.

## Checks without raw data

```bash
python tests/self_check.py
python scripts/popularity_regime_analysis.py --self-check-only
python scripts/training_budget_sensitivity.py --self-check-only
python scripts/all_user_uncertainty_analysis.py --self-check-only
python ledger/validate_protocol_ledger.py --self-check
python ledger/validate_protocol_ledger.py ledger/current-study-ledger.example.json --project-root .
```

## Prepare data

Follow `DATA.md`. The expected files are:

```text
data_raw/ml-25m/ratings.csv
data_raw/amazon-reviews-2023/Musical_Instruments_5core.csv
data_raw/amazon-reviews-2023/Industrial_and_Scientific_5core.csv
```

The repository does not redistribute these files.

## Run the configured experiments

Run commands from the repository root. The formal-v1 configurations use a 500-user cap; the all-user configurations save per-user metric rows locally under the ignored `results/raw/` directory.

```bash
python scripts/run_smoke.py --config configs/formal-movielens25m-500k-v1.yaml
python scripts/run_smoke.py --config configs/formal-amazon-reviews2023-musical-instruments-100k-v1.yaml
python scripts/run_smoke.py --config configs/formal-amazon-reviews2023-industrial-and-scientific-100k-v1.yaml

python scripts/run_smoke.py --config configs/fairness-movielens25m-500k-10epoch-v1.yaml
python scripts/run_smoke.py --config configs/fairness-amazon-musical-instruments-100k-10epoch-v1.yaml

python scripts/run_smoke.py --config configs/all-user-movielens25m-500k-10epoch-v1.yaml
python scripts/run_smoke.py --config configs/all-user-amazon-musical-instruments-100k-10epoch-v1.yaml
```

## Regenerate aggregate tables

```bash
python scripts/summarize_smoke.py
python scripts/paired_seed_margins.py
python scripts/training_budget_sensitivity.py
python scripts/popularity_regime_analysis.py
python scripts/all_user_uncertainty_analysis.py
```

The checked-in `results/tables/*.csv` files are machine-readable references. The matching Markdown files provide human-readable views of the same tables.

## Scope boundaries

- Input caps read source-file prefixes; they are not random samples or matched sampling fractions.
- The learned baselines are fixed local implementations, not tuned framework reference implementations.
- The bootstrap intervals are descriptive and conditional, with three seed clusters.
- Runtime values are local CPU wall-clock measurements and are not hardware-independent benchmarks.
- The popularity-regime analysis rules out one aggregate-concentration explanation within the tested samples; it does not identify a causal mechanism.
- The ledger is a retrospective mapping and does not establish prospective validation, causal-effect estimation, framework parity, or universal model ordering.
- C2/C3 local--RecBole diagnostic artifacts are not present and are not part of this public reproducibility claim.
- Publish only the payload locked by `MANIFEST.sha256`; verify the target GitHub release tree before allowing Zenodo to archive it.
