# Scripts

- `run_smoke.py`: run one YAML configuration and write per-run output under `results/raw/`.
- `check_dataset.py`: validate input loading, filtering, and sample counts for one configuration.
- `summarize_smoke.py`: generate consolidated run, mean/std, and NDCG-rank tables.
- `paired_seed_margins.py`: generate formal-v1 paired-seed margin tables.
- `training_budget_sensitivity.py`: compare formal-v1 and 10-epoch learned-baseline results.
- `popularity_regime_analysis.py`: compute item-concentration and head/mid/tail metrics.
- `all_user_uncertainty_analysis.py`: summarize all-user rankings and hierarchical paired bootstrap intervals.

All paths default to directories relative to the repository root. Run `python scripts/<name>.py --help` for supported overrides.
