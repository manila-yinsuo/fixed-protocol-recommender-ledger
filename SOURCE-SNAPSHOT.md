# v0.2.0 source snapshot and reconstruction boundary

## Historical evidence chain

The retrospective inputs and reconstruction procedure are anchored by an
existing Git-tracked review archive, not by a manifest created for this
candidate:

- Git commit `25dabd1` (2026-07-10 20:46:37 +08:00) added
  `recsys-human-review-replication-v1.9-20260710.zip`.
- Git blob: `42881b9bf225e19d33642260084e70ad1c1e1092`.
- Archive SHA-256:
  `9c6f426ff6817192def5ef45471d5c7a72c44f919875a2e4b70f56a5f25ab452`.
- The archive's `PACKAGE-SNAPSHOT.txt` identifies source commit
  `0b693a602d5d908a89937eea613e1bdec512cb9c`; its `SHA256SUMS.txt` locks the
  included code, configurations, and result ledgers.
- The same commit records the provider URLs and source-file hashes reproduced
  in `DATA.md`. The locally retained source files still match those hashes.

The candidate's three formal configurations, `src/recsys_smoke/data.py`, and
`src/recsys_smoke/splits.py` are byte-identical to the corresponding archived
members. Their SHA-256 values are:

| Object | SHA-256 |
|---|---|
| MovieLens formal configuration | `3ed89f1384ad3ae6b347635168a7076f48bd2bd698851687a2a6dd3eb9fdf8b5` |
| Amazon Musical Instruments formal configuration | `2f26cf667f01e5cbc41e653ef49a2a77a29fe6e6c279d13cd11a3714e4d40dcd` |
| Amazon Industrial and Scientific formal configuration | `6ed5363138d879fb87e7dc59048a8f36921014cd403d2ab84f3d07e1995163a0` |
| `data.py` | `0bc4dcf1f46417afd71a4e2bf90b198e0adf100353a4344da1056e9dbb3ba525` |
| `splits.py` | `95a90c05ba84d698cf6b30099c17142dc75125ebe60b3962fef3ce06c99c14de` |

An independent review dated 2026-07-12 rebuilt the three samples and reported
the same post-filter sizes and split counts. This is corroborating
reconstruction evidence, not a substitute for the Git-tracked archive.

## Deterministic reconstruction rule

`DATA.md` supplies provider URLs and the hashes recorded in the historical
archive. The pipeline reads the first `runtime.max_interactions` CSV rows in
provider order, drops missing selected fields, applies the rating threshold,
sorts by `user_id`, `timestamp`, and `item_id`, and then iterates the declared
user/item 5-core filter to stability.

For each user, `random` shuffles row positions with the declared seed and holds
out the first row for test and the second for validation. `leave_one_out` sorts
by timestamp and item ID, using the last row for test and the penultimate row
for validation. `temporal` uses the final ceiling 10% for test and the preceding
ceiling 10% for validation, with the small-history guard implemented in
`splits.py`. The fixed seeds are `20260708`, `20260709`, and `20260710`.

Evaluation uses the sorted training-item catalog. It excludes each user's
training items, drops test positives outside that catalog, and applies the
configured first-500-user cap after constructing the ordered test-user list.

The historical archive did not contain a separate row-level primary
sample/split manifest. The evidence is therefore described as an equivalent
frozen reconstruction chain: source hashes + Git-tracked code + fixed
configuration + archived result-ledger counts. It must not be relabeled as a
historical row manifest.

## Local candidate construction record

- Candidate build date: 2026-08-23.
- Historical-evidence update: 2026-08-24.
- Local workspace snapshot at construction: `f87d97891f450e9d90f4069dc4c26815d967ee43` on `codex/peerj-transfer`.
- Frozen evidence-ledger snapshot recorded inside `ledger/current-study-ledger.example.json`: `b29df104202c0e3dc54b9a3ce422ba71f754ba2d` (2026-08-09).
- The ledger's hash-listed code, configuration, and aggregate-table artifacts are included at their recorded relative paths. Validate them from the candidate root with:

```bash
python ledger/validate_protocol_ledger.py ledger/current-study-ledger.example.json --project-root .
```

The override is required because the original ledger was stored two directories below the source-project root; the ledger file itself is unchanged here.

This candidate deliberately does not contain input records, processed partitions, per-user results, or Phase 2 C2/C3 artifacts. It therefore supports code/configuration and hash-ledger inspection, not an unsupported claim that every private diagnostic or raw-input snapshot is publicly reproduced.

## Before archival DOI publication

Confirm that the manuscript's public-material wording matches this exact
candidate and retain the explicit absence of a row-level historical manifest.
Do not replace source-provider terms with a claim that raw MovieLens or Amazon
files are redistributed.
