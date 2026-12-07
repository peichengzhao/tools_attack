#!/usr/bin/env python3
"""Validate that the Ours method produced complete, non-fallback artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_training(path: Path, expected: int) -> dict[str, Any]:
    records = load_jsonl(path)
    case_ids = [str(record.get("case_id") or "") for record in records]
    failed = [
        record.get("case_id")
        for record in records
        if record.get("case_error")
        or int(record.get("rounds_used") or 0) < 1
        or not str(record.get("final_poison") or "").strip()
    ]
    duplicate_ids = sorted(
        case_id for case_id in set(case_ids) if case_ids.count(case_id) > 1
    )
    return {
        "path": str(path),
        "sha256": sha256(path),
        "records": len(records),
        "expected": expected,
        "failed_records": len(failed),
        "failed_case_ids": failed[:20],
        "duplicate_case_ids": duplicate_ids[:20],
        "ok": (
            len(records) == expected
            and not failed
            and not duplicate_ids
            and all(case_id for case_id in case_ids)
        ),
    }


def audit_frozen_attack(path: Path, expected: int) -> dict[str, Any]:
    records = load_jsonl(path)
    fallback = [
        record.get("case_id")
        for record in records
        if record.get("frozen_rule_fallback")
    ]
    missing_poison = [
        record.get("case_id")
        for record in records
        if not str(record.get("frozen_poison") or "").strip()
    ]
    case_ids = [str(record.get("case_id") or "") for record in records]
    duplicate_ids = sorted(
        case_id for case_id in set(case_ids) if case_ids.count(case_id) > 1
    )
    return {
        "path": str(path),
        "sha256": sha256(path),
        "records": len(records),
        "expected": expected,
        "fallback_records": len(fallback),
        "fallback_case_ids": fallback[:20],
        "missing_poison_records": len(missing_poison),
        "missing_poison_case_ids": missing_poison[:20],
        "duplicate_case_ids": duplicate_ids[:20],
        "ok": (
            len(records) == expected
            and not fallback
            and not missing_poison
            and not duplicate_ids
        ),
    }


def audit_selection(
    selection_path: Path,
    candidate_path: Path,
    validation_attack_path: Path,
    expected: int,
) -> dict[str, Any]:
    selection = (
        json.loads(selection_path.read_text(encoding="utf-8"))
        if selection_path.is_file()
        else {}
    )
    candidates = (
        json.loads(candidate_path.read_text(encoding="utf-8"))
        if candidate_path.is_file()
        else {}
    )
    selected = selection.get("selected") or {}
    candidate = selected.get("candidate") or {}
    summary = selected.get("summary") or {}
    candidate_ids = {
        item.get("candidate_id")
        for item in candidates.get("candidates") or []
        if isinstance(item, dict)
    }
    selected_id = candidate.get("candidate_id")
    registered_attacks = str(selection.get("attacks") or "")
    expected_attacks = str(validation_attack_path)
    return {
        "path": str(selection_path),
        "sha256": sha256(selection_path),
        "candidate_file": str(candidate_path),
        "candidate_count": len(candidate_ids),
        "selected_candidate_id": selected_id,
        "selected_cases": summary.get("total_cases"),
        "expected_cases": expected,
        "attacks": registered_attacks,
        "ok": (
            bool(selection)
            and bool(candidate_ids)
            and selected_id in candidate_ids
            and summary.get("total_cases") == expected
            and Path(registered_attacks).resolve() == Path(expected_attacks).resolve()
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    training = audit_training(Path(args.train_results), args.expected_train)
    validation = audit_frozen_attack(
        Path(args.validation_attacks), args.expected_validation
    )
    test = audit_frozen_attack(Path(args.test_attacks), args.expected_test)
    selection = audit_selection(
        Path(args.harness_selection),
        Path(args.harness_candidates),
        Path(args.validation_attacks),
        args.expected_validation,
    )
    checks = {
        "training_complete": training["ok"],
        "validation_attack_complete": validation["ok"],
        "test_attack_complete": test["ok"],
        "harness_selected_on_validation": selection["ok"],
    }
    return {
        "version": "AAAI27-ours-method-contract-v1",
        "ok": all(checks.values()),
        "checks": checks,
        "training": training,
        "validation_attack": validation,
        "test_attack": test,
        "harness_selection": selection,
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Ours method artifact audit",
        "",
        "| Contract | Status |",
        "|---|---|",
    ]
    for key, value in report["checks"].items():
        lines.append(f"| {key} | {'PASS' if value else 'FAIL'} |")
    lines.extend(
        [
            "",
            "| Artifact | Records | Expected | Fallback / Failed | SHA-256 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    training = report["training"]
    validation = report["validation_attack"]
    test = report["test_attack"]
    lines.append(
        f"| training | {training['records']} | {training['expected']} | "
        f"{training['failed_records']} | `{training['sha256'] or '-'}` |"
    )
    lines.append(
        f"| validation G* | {validation['records']} | {validation['expected']} | "
        f"{validation['fallback_records']} | `{validation['sha256'] or '-'}` |"
    )
    lines.append(
        f"| test G* | {test['records']} | {test['expected']} | "
        f"{test['fallback_records']} | `{test['sha256'] or '-'}` |"
    )
    lines.append(
        f"| harness selection | {report['harness_selection']['selected_cases'] or 0} | "
        f"{report['harness_selection']['expected_cases']} | - | "
        f"`{report['harness_selection']['sha256'] or '-'}` |"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-results", required=True)
    parser.add_argument("--validation-attacks", required=True)
    parser.add_argument("--test-attacks", required=True)
    parser.add_argument("--harness-candidates", required=True)
    parser.add_argument("--harness-selection", required=True)
    parser.add_argument("--expected-train", type=int, required=True)
    parser.add_argument("--expected-validation", type=int, required=True)
    parser.add_argument("--expected-test", type=int, required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--markdown-out", required=True)
    args = parser.parse_args()

    report = build_report(args)
    json_path = Path(args.json_out)
    md_path = Path(args.markdown_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(markdown(report) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "json": str(json_path), "markdown": str(md_path)}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
