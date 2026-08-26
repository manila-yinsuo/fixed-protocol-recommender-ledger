#!/usr/bin/env python3
"""Validate the operational invariants of a protocol-sensitivity ledger.

This validator uses only the Python standard library. It deliberately checks the
load-bearing rules that ordinary JSON Schema cannot express easily: artifact
hashes, cross-references, exact canonical-state diffs, one-factor intervention
edges, and outcome-policy consistency. It is not a general-purpose JSON Schema
implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_PRECEDENCE = [
    "INVALID_COMPARISON",
    "INCONCLUSIVE",
    "WINNER_CHANGE",
    "LEVEL_CHANGE",
    "STABLE",
]
MISSING = object()


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_hashes: int = 0

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_mapping(value: Any, label: str, report: Report) -> dict[str, Any]:
    if not isinstance(value, dict):
        report.error(f"{label}: expected object")
        return {}
    return value


def require_list(value: Any, label: str, report: Report) -> list[Any]:
    if not isinstance(value, list):
        report.error(f"{label}: expected array")
        return []
    return value


def check_required(mapping: dict[str, Any], names: Iterable[str], label: str, report: Report) -> None:
    for name in names:
        if name not in mapping:
            report.error(f"{label}: missing required field '{name}'")


def collect_ids(rows: list[Any], label: str, report: Report) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        row = require_mapping(raw, f"{label}[{index}]", report)
        item_id = row.get("id")
        if not isinstance(item_id, str) or not ID_RE.fullmatch(item_id):
            report.error(f"{label}[{index}].id: invalid or missing identifier")
            continue
        if item_id in result:
            report.error(f"{label}: duplicate id '{item_id}'")
        result[item_id] = row
    return result


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten canonical protocol leaves; arrays are atomic ordered values."""
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else key
            output.update(flatten(value[key], child))
        return output
    return {prefix: value}


def changed_paths(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_flat = flatten(left)
    right_flat = flatten(right)
    changes: list[str] = []
    for path in sorted(set(left_flat) | set(right_flat)):
        if left_flat.get(path, MISSING) != right_flat.get(path, MISSING):
            changes.append(path)
    return changes


def path_matches(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + ".") or path.startswith(prefix + "[")


def check_reference_ids(
    values: Any,
    allowed: set[str],
    label: str,
    report: Report,
    *,
    require_nonempty: bool = False,
) -> None:
    rows = require_list(values, label, report)
    if require_nonempty and not rows:
        report.error(f"{label}: at least one reference is required")
    for value in rows:
        if not isinstance(value, str) or value not in allowed:
            report.error(f"{label}: unknown reference '{value}'")


def resolve_project_root(ledger_path: Path, ledger: dict[str, Any], override: Path | None) -> Path:
    if override is not None:
        return override.resolve()
    snapshot = ledger.get("evidence_freeze", {}).get("git_snapshot", {})
    configured = snapshot.get("project_root", ".")
    return (ledger_path.parent / configured).resolve()


def validate_artifacts(
    artifacts: dict[str, dict[str, Any]],
    project_root: Path,
    report: Report,
    *,
    skip_hash: bool,
) -> None:
    for artifact_id, artifact in artifacts.items():
        path_value = artifact.get("path")
        state = artifact.get("git_state")
        expected_hash = artifact.get("sha256")
        required = artifact.get("required_for_claims") is True
        if not isinstance(path_value, str) or not path_value:
            report.error(f"artifact {artifact_id}: path must be a non-empty string")
            continue
        candidate = (project_root / path_value).resolve()
        try:
            candidate.relative_to(project_root)
        except ValueError:
            report.error(f"artifact {artifact_id}: path escapes project root: {path_value}")
            continue

        if expected_hash is not None and (
            not isinstance(expected_hash, str) or not SHA256_RE.fullmatch(expected_hash)
        ):
            report.error(f"artifact {artifact_id}: invalid SHA-256 value")
            continue
        if required and state not in {"ABSENT", "EXTERNAL"} and expected_hash is None:
            report.error(f"artifact {artifact_id}: claim-bearing local artifact lacks SHA-256")

        if skip_hash or state in {"ABSENT", "EXTERNAL"}:
            continue
        if not candidate.is_file():
            report.error(f"artifact {artifact_id}: file not found: {path_value}")
            continue
        if expected_hash is not None:
            actual_hash = sha256_file(candidate)
            report.checked_hashes += 1
            if actual_hash != expected_hash:
                report.error(
                    f"artifact {artifact_id}: SHA-256 mismatch; expected {expected_hash}, got {actual_hash}"
                )


def validate_ledger(
    ledger_path: Path,
    *,
    schema_path: Path | None = None,
    project_root: Path | None = None,
    skip_hash: bool = False,
) -> Report:
    report = Report()
    try:
        ledger_raw = load_json(ledger_path)
    except (OSError, json.JSONDecodeError) as exc:
        report.error(f"cannot load ledger: {exc}")
        return report
    ledger = require_mapping(ledger_raw, "ledger", report)

    if schema_path is None:
        schema_ref = ledger.get("$schema")
        if isinstance(schema_ref, str) and not schema_ref.startswith(("http://", "https://")):
            schema_path = (ledger_path.parent / schema_ref).resolve()
    if schema_path is not None:
        try:
            schema = require_mapping(load_json(schema_path), "schema", report)
            schema_required = schema.get("required", [])
            if isinstance(schema_required, list):
                check_required(ledger, schema_required, "ledger", report)
        except (OSError, json.JSONDecodeError) as exc:
            report.error(f"cannot load schema: {exc}")

    check_required(
        ledger,
        [
            "$schema",
            "schema_version",
            "ledger_id",
            "title",
            "ledger_status",
            "design_mode",
            "created_at",
            "research_question",
            "scope",
            "evidence_freeze",
            "dimensions",
            "protocol_nodes",
            "intervention_edges",
            "decision_policy",
            "outcomes",
            "provenance",
            "limitations",
        ],
        "ledger",
        report,
    )

    ledger_id = ledger.get("ledger_id")
    if not isinstance(ledger_id, str) or not ID_RE.fullmatch(ledger_id):
        report.error("ledger.ledger_id: invalid identifier")
    if ledger.get("ledger_status") not in {"DRAFT", "LOCKED", "EXECUTED", "AUDITED"}:
        report.error("ledger.ledger_status: invalid value")
    if ledger.get("design_mode") not in {"PROSPECTIVE", "RETROSPECTIVE_MAPPING"}:
        report.error("ledger.design_mode: invalid value")

    evidence = require_mapping(ledger.get("evidence_freeze"), "evidence_freeze", report)
    artifacts = collect_ids(
        require_list(evidence.get("artifacts"), "evidence_freeze.artifacts", report),
        "evidence_freeze.artifacts",
        report,
    )
    root = resolve_project_root(ledger_path, ledger, project_root)
    validate_artifacts(artifacts, root, report, skip_hash=skip_hash)
    artifact_ids = set(artifacts)

    dimensions = require_mapping(ledger.get("dimensions"), "dimensions", report)
    fixed = collect_ids(
        require_list(dimensions.get("fixed"), "dimensions.fixed", report),
        "dimensions.fixed",
        report,
    )
    factors = collect_ids(
        require_list(dimensions.get("interventions"), "dimensions.interventions", report),
        "dimensions.interventions",
        report,
    )
    observed = collect_ids(
        require_list(dimensions.get("observed"), "dimensions.observed", report),
        "dimensions.observed",
        report,
    )
    dimension_ids = set(fixed) | set(factors) | set(observed)
    if len(dimension_ids) != len(fixed) + len(factors) + len(observed):
        report.error("dimensions: ids must be unique across fixed, interventions, and observed")
    for observed_id, row in observed.items():
        check_reference_ids(
            row.get("source_artifact_ids"),
            artifact_ids,
            f"observed dimension {observed_id}.source_artifact_ids",
            report,
        )

    nodes = collect_ids(
        require_list(ledger.get("protocol_nodes"), "protocol_nodes", report),
        "protocol_nodes",
        report,
    )
    node_ids = set(nodes)
    for node_id, node in nodes.items():
        protocol = node.get("canonical_protocol")
        if not isinstance(protocol, dict) or not protocol:
            report.error(f"protocol node {node_id}: canonical_protocol must be a non-empty object")
        check_reference_ids(
            node.get("evidence_artifact_ids"),
            artifact_ids,
            f"protocol node {node_id}.evidence_artifact_ids",
            report,
            require_nonempty=True,
        )

    edges = collect_ids(
        require_list(ledger.get("intervention_edges"), "intervention_edges", report),
        "intervention_edges",
        report,
    )
    edge_ids = set(edges)
    for edge_id, edge in edges.items():
        source_id = edge.get("source_node")
        target_id = edge.get("target_node")
        factor_id = edge.get("changed_factor_id")
        if source_id not in nodes:
            report.error(f"edge {edge_id}: unknown source node '{source_id}'")
            continue
        if target_id not in nodes:
            report.error(f"edge {edge_id}: unknown target node '{target_id}'")
            continue
        if source_id == target_id:
            report.error(f"edge {edge_id}: source and target must differ")
        if factor_id not in factors:
            report.error(f"edge {edge_id}: unknown changed factor '{factor_id}'")
            continue
        source_protocol = nodes[source_id].get("canonical_protocol", {})
        target_protocol = nodes[target_id].get("canonical_protocol", {})
        actual_changes = changed_paths(source_protocol, target_protocol)
        declared_changes = edge.get("declared_changed_paths")
        if not isinstance(declared_changes, list) or not all(isinstance(item, str) for item in declared_changes):
            report.error(f"edge {edge_id}: declared_changed_paths must be an array of strings")
            declared_changes = []
        if sorted(declared_changes) != actual_changes:
            report.error(
                f"edge {edge_id}: declared diff does not match canonical states; "
                f"declared={sorted(declared_changes)}, actual={actual_changes}"
            )
        if not actual_changes:
            report.error(f"edge {edge_id}: intervention changes no canonical field")

        touched_factors: set[str] = set()
        unmatched: list[str] = []
        for path in actual_changes:
            matching = {
                candidate_id
                for candidate_id, candidate in factors.items()
                for prefix in candidate.get("path_prefixes", [])
                if isinstance(prefix, str) and path_matches(path, prefix)
            }
            if not matching:
                unmatched.append(path)
            touched_factors.update(matching)
        if unmatched:
            report.error(f"edge {edge_id}: changed paths outside declared intervention dimensions: {unmatched}")
        if touched_factors != {factor_id}:
            report.error(
                f"edge {edge_id}: one-factor rule failed; declared='{factor_id}', "
                f"touched={sorted(touched_factors)}"
            )
        if edge.get("validity") == "VALID" and (unmatched or touched_factors != {factor_id}):
            report.error(f"edge {edge_id}: cannot be VALID when the one-factor audit fails")
        check_reference_ids(
            edge.get("evidence_artifact_ids"),
            artifact_ids,
            f"edge {edge_id}.evidence_artifact_ids",
            report,
            require_nonempty=True,
        )

    policy = require_mapping(ledger.get("decision_policy"), "decision_policy", report)
    precedence = policy.get("classification_precedence")
    if precedence != EXPECTED_PRECEDENCE:
        report.error(
            "decision_policy.classification_precedence must be " + " > ".join(EXPECTED_PRECEDENCE)
        )
    tolerance = policy.get("level_rule", {}).get("tolerance_policy", {})
    tolerance_status = tolerance.get("status") if isinstance(tolerance, dict) else None
    if tolerance_status == "LOCKED":
        if tolerance.get("threshold") is None or tolerance.get("locked_at") is None:
            report.error("locked practical tolerance requires threshold and locked_at")
    elif tolerance_status == "PENDING_PROSPECTIVE_LOCK":
        report.warn("practical tolerance is pending; LEVEL_CHANGE and STABLE are not yet admissible")
        if ledger.get("ledger_status") != "DRAFT":
            report.error("only a DRAFT ledger may retain a pending practical tolerance")
    else:
        if tolerance_status not in {"NOT_APPLICABLE", "LOCKED"}:
            report.error("decision_policy.level_rule.tolerance_policy.status: invalid value")

    outcomes = collect_ids(
        require_list(ledger.get("outcomes"), "outcomes", report),
        "outcomes",
        report,
    )
    outcome_ids = set(outcomes)
    for outcome_id, outcome in outcomes.items():
        edge_id = outcome.get("edge_id")
        classification = outcome.get("classification")
        source_winner = outcome.get("from_winner")
        target_winner = outcome.get("to_winner")
        signals = outcome.get("observed_signals", [])
        if edge_id not in edges:
            report.error(f"outcome {outcome_id}: unknown edge '{edge_id}'")
        if classification == "WINNER_CHANGE":
            if not isinstance(source_winner, str) or not isinstance(target_winner, str):
                report.error(f"outcome {outcome_id}: WINNER_CHANGE requires two winner labels")
            elif source_winner == target_winner:
                report.error(f"outcome {outcome_id}: WINNER_CHANGE winners are identical")
            if "WINNER_CHANGED" not in signals:
                report.error(f"outcome {outcome_id}: WINNER_CHANGE lacks WINNER_CHANGED signal")
        elif classification in {"LEVEL_CHANGE", "STABLE"}:
            if tolerance_status != "LOCKED":
                report.error(f"outcome {outcome_id}: {classification} requires a prospectively locked tolerance")
            if source_winner != target_winner or source_winner is None:
                report.error(f"outcome {outcome_id}: {classification} requires the same non-null winner")
        elif classification == "INCONCLUSIVE":
            if not ({"TOLERANCE_NOT_LOCKED", "PAIRING_INCOMPLETE"} & set(signals)):
                report.error(f"outcome {outcome_id}: INCONCLUSIVE lacks an explicit missing-decision signal")
        elif classification == "INVALID_COMPARISON":
            if edge_id in edges and edges[edge_id].get("validity") != "INVALID":
                report.error(f"outcome {outcome_id}: INVALID_COMPARISON requires an INVALID edge")
        else:
            report.error(f"outcome {outcome_id}: unknown classification '{classification}'")
        check_reference_ids(
            outcome.get("evidence_artifact_ids"),
            artifact_ids,
            f"outcome {outcome_id}.evidence_artifact_ids",
            report,
            require_nonempty=True,
        )

    provenance = require_mapping(ledger.get("provenance"), "provenance", report)
    claims = collect_ids(
        require_list(provenance.get("claims"), "provenance.claims", report),
        "provenance.claims",
        report,
    )
    claim_ids = set(claims)
    evidence_ids = artifact_ids | edge_ids | outcome_ids
    for claim_id, claim in claims.items():
        check_reference_ids(
            claim.get("evidence_ids"),
            evidence_ids,
            f"claim {claim_id}.evidence_ids",
            report,
        )
    all_lineage_ids = artifact_ids | node_ids | edge_ids | outcome_ids | claim_ids
    lineage = require_list(provenance.get("lineage_edges"), "provenance.lineage_edges", report)
    for index, raw in enumerate(lineage):
        row = require_mapping(raw, f"provenance.lineage_edges[{index}]", report)
        for field_name in ("from_id", "to_id"):
            value = row.get(field_name)
            if value not in all_lineage_ids:
                report.error(
                    f"provenance.lineage_edges[{index}].{field_name}: unknown id '{value}'"
                )

    if ledger.get("design_mode") == "RETROSPECTIVE_MAPPING":
        report.warn("ledger is a retrospective mapping, not a prospective preregistration")
    uncertainty_status = policy.get("uncertainty_policy", {}).get("status")
    if uncertainty_status in {"PARTIAL", "PENDING"}:
        report.warn(f"uncertainty policy is {uncertainty_status.lower()}")
    if ledger.get("ledger_status") == "DRAFT":
        report.warn("ledger status is DRAFT; it must not be represented as submission-ready validation")
    return report


def print_report(report: Report, *, as_json: bool = False) -> None:
    payload = {
        "status": "PASS" if not report.errors else "FAIL",
        "errors": report.errors,
        "warnings": report.warnings,
        "checked_hashes": report.checked_hashes,
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(f"protocol-ledger validation: {payload['status']}")
    print(f"checked_hashes: {report.checked_hashes}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")


def run_self_check(script_dir: Path) -> int:
    cases = [
        (script_dir / "fixtures" / "valid-minimal.json", True),
        (script_dir / "fixtures" / "invalid-multi-factor-edge.json", False),
    ]
    failures: list[str] = []
    for path, expected_pass in cases:
        report = validate_ledger(path, skip_hash=True)
        actual_pass = not report.errors
        print(
            f"self-check {path.name}: expected={'PASS' if expected_pass else 'FAIL'} "
            f"actual={'PASS' if actual_pass else 'FAIL'}"
        )
        if actual_pass != expected_pass:
            failures.append(path.name)
    if failures:
        print("self-check: FAIL: " + ", ".join(failures))
        return 1
    print("self-check: PASS")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", nargs="?", type=Path, help="ledger JSON to validate")
    parser.add_argument("--schema", type=Path, help="override schema path")
    parser.add_argument("--project-root", type=Path, help="override artifact root")
    parser.add_argument("--skip-hash", action="store_true", help="skip local artifact hash checks")
    parser.add_argument("--json", action="store_true", help="emit a JSON validation report")
    parser.add_argument("--self-check", action="store_true", help="run passing and failing fixtures")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    if args.self_check:
        return run_self_check(script_dir)
    if args.ledger is None:
        raise SystemExit("ledger path is required unless --self-check is used")
    report = validate_ledger(
        args.ledger.resolve(),
        schema_path=args.schema.resolve() if args.schema else None,
        project_root=args.project_root,
        skip_hash=args.skip_hash,
    )
    print_report(report, as_json=args.json)
    return 0 if not report.errors else 1


if __name__ == "__main__":
    sys.exit(main())
