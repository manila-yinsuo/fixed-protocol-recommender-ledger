# PeerJ reproducibility notes

This package is the public-material candidate for the bounded retrospective protocol-sensitivity record. It provides the local recommender implementation, fixed configurations, aggregate result tables, data-acquisition checks, and a machine-checkable ledger for claim provenance.

`SOURCE-SNAPSHOT.md` traces the provider hashes and reconstruction procedure to
the Git-tracked 2026-07-10 review archive. That archive locks the formal
configurations, input and split code, and result-ledger counts. It did not
contain a separate row-level sample/split manifest, and this package does not
claim otherwise.

The public claim excludes MovieLens and Amazon raw records, processed arrays, per-user metrics, and C2/C3 local--RecBole diagnostic artifacts. Readers obtain the source datasets from their original providers under the applicable terms in `DATA.md`.

The ledger validator checks recorded artifact hashes, identifiers, cross-references, canonical-state differences, declared intervention paths, outcome-policy conditions, and claim lineage. It does not prove that a recorded canonical dimension is a scientifically atomic cause, validate framework parity, or create the missing prospective practical tolerance.

This is a manifest-locked release candidate, not evidence that an external release already exists. Before release, compare the target GitHub tree with `MANIFEST.sha256`; then obtain explicit authorization for the GitHub tag and version-specific Zenodo archive. Cite the version DOI rather than an all-versions identifier in the manuscript.
