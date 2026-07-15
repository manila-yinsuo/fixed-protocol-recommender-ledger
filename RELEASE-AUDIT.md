# Public-release candidate audit

- Audit date: 2026-07-15
- Candidate path: `recsys-protocol-study/public-release-candidate/`
- Source project commit: `528631c`
- Publication target: `https://github.com/manila-yinsuo/fixed-protocol-recommender-ledger`, release `v0.1.0`
- Scope: privacy, secrets, data redistribution, code licensing, payload size, inventory, and no-data checks
- Boundary at audit completion: the public repository existed but was empty; push, remote verification, tag, and release followed only after this candidate passed

## Verdict

| Area | Status | Evidence |
|---|---|---|
| Personal/private material | PASS | No home-directory path, local-vault path, email address, reviewer name, or internal reviewer-feedback marker found |
| Secrets | PASS WITH TOOLING LIMIT | No key/token/password/private-key pattern found; `gitleaks` was not installed, so the check used explicit regular expressions |
| Raw data | PASS | `data_raw/` contains only its README; no MovieLens or Amazon payload is present |
| Per-user data | PASS | `results/raw/` contains only its README; no per-user metric rows are present |
| Data authorization boundary | PASS | MovieLens and Amazon files are download-only and documented in `DATA.md`; neither dataset is redistributed |
| Vendored third-party code/binaries | PASS | No vendored dependency tree or binary payload was found; dependencies are named only in `requirements-current.txt` |
| Aggregate results | PASS | 20 CSV/Markdown files match the current source-project tables byte for byte |
| Large files | PASS | Candidate total size: 464KB; largest file: 50,478 bytes; no file exceeds 1MiB |
| Functional checks | PASS | Four no-data checks pass under Python 3.11.15; all seven script CLIs accept `--help`; seven YAML configs and `CITATION.cff` parse successfully |
| Code license | PASS | Authors selected MIT; the standard license text is included in `LICENSE` and declared in `CITATION.cff` |

**Publication readiness: READY FOR PUBLICATION.** Privacy, licensing, data-redistribution, functional, and size checks found no release-blocking payload.

## Included whitelist

- 7 fixed experiment configurations: three formal-v1, two 10-epoch, and two all-user configs.
- 7 execution/analysis scripts.
- 7 files under `src/recsys_smoke/`.
- 1 synthetic-data self-check file.
- 20 aggregate result files: 10 CSV tables and 10 matching Markdown views.
- `README.md`, `DATA.md`, `CITATION.cff`, `LICENSE`, `.gitignore`, exact requirements, and directory-boundary READMEs.

## Explicit exclusions

- `data_raw/` payloads, including MovieLens and Amazon files.
- `data_processed/` payloads.
- `results/raw/`, including all per-user rows and seed-level raw outputs.
- Manuscripts, author addresses/emails, biographies, submission forms, internal audit reports, and reviewer-feedback directories.
- Virtual environments, logs, TensorBoard files, caches, `.DS_Store`, ZIP files, PDFs, fonts, and IEEE template assets.
- RecBole sanity materials because matched-ledger framework parity is outside the manuscript's empirical claim.
- Obsolete smoke configs and the All_Beauty chain-validation result.

## Data authorization findings

1. MovieLens 25M permits research use under conditions in the source README and prohibits redistribution without separate permission. The candidate provides the GroupLens download URL and hashes but no dataset file.
2. Amazon Reviews 2023 does not provide the selected files under a standard open-source license. The candidate provides source URLs and hashes, describes research-use caution, and includes no downloaded Amazon record.
3. Checked-in results are aggregate experiment outputs. No original record or user-level result is included.
4. Python dependencies are not copied into the candidate; their own licenses remain with their upstream packages.

## Functional evidence

The following checks completed successfully:

```text
Python 3.11.15
self_check: OK
popularity_regime_analysis self-check: OK
training_budget_sensitivity self-check passed
all_user_uncertainty_analysis self-check passed
7 script --help checks: OK
7 YAML configs parsed: OK
CITATION.cff parsed: OK
20 aggregate tables matched source: OK
```

Full experiments were not rerun because the public candidate intentionally contains no raw data.

## Post-audit publication procedure

1. Push the audited root contents to the empty public repository.
2. Clone the pushed `main` branch and verify it against `MANIFEST.sha256`.
3. Create release/tag `v0.1.0` from the verified commit.
4. Backfill the manuscript's Code Availability/Reproducibility wording with the real URL and release identifier; never publish a placeholder URL.
