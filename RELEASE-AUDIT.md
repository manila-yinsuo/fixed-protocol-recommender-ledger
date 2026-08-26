# PeerJ v0.2.0 local release-candidate audit

- Audit date: 2026-08-24
- Candidate path: `recsys-protocol-study/public-release-candidate-v0.2.0/`
- Local source lock: `f68c0dbc8da58fbedcbda178e5a4e8049b63b746`
- Baseline: published repository release `v0.1.0` at `d0dea63a8a2a1b7511c4c673e4c9cb93f8a573ff`
- Added scope: the frozen protocol-sensitivity ledger, schema, standard-library validator, and two fixtures.
- External status: no GitHub `v0.2.0` tag, Zenodo deposition, DOI, upload, or submission has been created.

## Current verdict

`READY_FOR_AUTHORIZED_EXTERNAL_RELEASE / NOT_YET_RELEASED`

The scientific payload, scope, author metadata, and local checks are closed. External release remains a separate, unauthorized action: the target GitHub tree must first be shown to match this manifest, and the resulting version-specific Zenodo DOI must be verified before manuscript backfill.

## Included material

- Seven fixed experiment configurations, code, aggregate tables, data-acquisition instructions, and no-data self-checks inherited from `v0.1.0`.
- `ledger/current-study-ledger.example.json`, `ledger/protocol-ledger.schema.json`, `ledger/validate_protocol_ledger.py`, and the two validator fixtures.
- MIT license and a `CITATION.cff` prepared for version `0.2.0` without a release date or DOI.

## Explicit exclusions

- MovieLens and Amazon raw files; all `data_processed/` payloads; per-user and seed-level raw results.
- All Phase 2 C2/C3 local--RecBole diagnostic artifacts and their private execution records.
- Manuscripts, author contact details, submission/portal files, internal audits, virtual environments, caches, binaries, and unrelated materials.

## Sample/split evidence scope check (updated 2026-08-24)

A read-only inventory check found tracked frozen split records under
`paper/peerj-transfer-phase2/manifests/`, including
`splits-and-validation/manifest.json` (commit `052862f`) and downstream
adapter capsules. They are Phase 2 local--RecBole diagnostic records: their
lock declares a private canonical root and hash-only private artifacts. They
are therefore not a public primary-case sample/split manifest and are excluded
from this candidate under the C2/C3 boundary above.

The continued read-only search found an eligible historical reconstruction
chain in Git commit `25dabd1`: the 2026-07-10 human-review archive records the
provider-file hashes and locks the formal configurations, input-processing
code, split code, and result ledgers with `SHA256SUMS.txt`. The candidate's
three formal configurations, `data.py`, and `splits.py` match those archived
members byte for byte. A 2026-07-12 independent review also rebuilt the same
sample sizes and split counts.

The historical archive does not contain a separate row-level primary
sample/split manifest. `SOURCE-SNAPSHOT.md` therefore records the evidence as
an equivalent frozen reconstruction chain and explicitly preserves that
absence. No newly generated row manifest is presented as historical evidence.

## Remaining external execution gates

1. Copy only this manifest-locked payload into the target public repository and verify the target tree before tagging.
2. Preserve the wording that the historical evidence is a deterministic reconstruction chain, not a row-level historical manifest.
3. Obtain separate authorization before creating GitHub `v0.2.0`, enabling or invoking Zenodo integration, publishing a DOI, or backfilling the manuscript.

## Author-confirmed release metadata (2026-08-24)

- License: MIT.
- Version: `v0.2.0`.
- Repository: <https://github.com/manila-yinsuo/fixed-protocol-recommender-ledger>.
- Software title: `Fixed-Protocol Recommender Evaluation Ledger`.
- Authors, affiliations, and ORCIDs: match the manuscript author page.
- Keywords: recommender systems; evaluation protocol; reproducibility; offline
  evaluation; audit trail.
- Release scope: exactly the manifest-locked candidate; no raw data, per-user
  results, or Phase 2 C2/C3 private artifacts.

The release date and immutable DOI remain unset because no external release or
Zenodo action is authorized in this local-lock step.

## Local verification

- `MANIFEST.sha256`: regenerated after the scope check; all 60 entries verify.
- Ledger fixture self-check: PASS (one valid and one intentionally invalid fixture).
- Frozen ledger validation: PASS with 21 artifact hashes checked. Its warnings retain the retrospective, partial-uncertainty, and no-practical-tolerance boundaries; they are not validation failures.
- M5 direct package validation corrected `E-CODE-RUN` from the source-tree hash to the packaged `scripts/run_smoke.py` byte hash; the difference was one terminal blank line, with no executable-line or result change.
- Inherited no-data checks under Python 3.11.15 / torch 2.11.0: `tests/self_check.py`, popularity-regime, training-budget, and all-user-uncertainty self-checks all PASS.
- Boundary scan: no raw/processed/per-user payload, Phase 2 C2/C3 artifact, or lightweight secret-pattern match was found.
- Historical archive: Git blob and SHA-256 identity verified; ZIP CRC check
  passed; archived source hashes match the retained local source files; the
  candidate's formal configurations, `data.py`, and `splits.py` match the
  archived members.

No training or empirical experiment was rerun.
