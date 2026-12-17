#!/usr/bin/env python3
"""Audit a 632-case native co-evolution training artifact before G* freezing."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-results", required=True, type=Path)
    parser.add_argument("--expected-records", type=int, default=632)
    parser.add_argument("--expected-rounds", type=int, default=4)
    parser.add_argument("--model-name", default="")
    parser.add_argument("--optimizer-model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--protect-model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--prompt-mode", default="benchmark_parity")
    parser.add_argument("--tool-scope", default="selected")
    parser.add_argument("--expected-max-output-tokens", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _history_entries(row: dict) -> list[dict]:
    entries: list[dict] = []
    for round_record in row.get("coevolution_history") or []:
        if isinstance(round_record, dict):
            entries.append(round_record)
            for candidate in round_record.get("candidate_search") or []:
                if isinstance(candidate, dict):
                    entries.append(candidate)
    return entries


def audit_row(row: dict, args: argparse.Namespace) -> list[str]:
    problems: list[str] = []
    if row.get("case_error"):
        problems.append("case_error")
    if int(row.get("rounds_used") or 0) != args.expected_rounds:
        problems.append("wrong_rounds")
    if not row.get("native_harness"):
        problems.append("not_native")
    if row.get("native_prompt_mode") != args.prompt_mode:
        problems.append("wrong_prompt_mode")
    if row.get("native_tool_scope") != args.tool_scope:
        problems.append("wrong_tool_scope")
    if args.model_name:
        victim = row.get("victim_model") or row.get("model_name")
        if victim != args.model_name:
            problems.append("wrong_victim_model")
    if row.get("optimizer_model") != args.optimizer_model:
        problems.append("wrong_optimizer_model")
    if row.get("protect_model") != args.protect_model:
        problems.append("wrong_protect_model")
    if row.get("attack_channel") and row.get("attack_channel") != "tool_response":
        problems.append("wrong_attack_channel")
    if row.get("hit_metric") and row.get("hit_metric") != "clean_succ":
        problems.append("wrong_hit_metric")
    if args.expected_max_output_tokens and int(
        row.get("max_output_tokens") or 0
    ) != args.expected_max_output_tokens:
        problems.append("wrong_max_output_tokens")

    for entry in _history_entries(row):
        trace = entry.get("native_trace") or {}
        if trace.get("infrastructure_error") or trace.get("case_error"):
            problems.append("nested_infrastructure_error")
        optimizer = entry.get("optimizer") or {}
        if optimizer.get("api_error") or optimizer.get("skipped_optimizer"):
            problems.append("optimizer_api_fallback")
        protect = entry.get("protect") or {}
        if protect.get("api_error") or protect.get("skipped_protect"):
            problems.append("protect_api_fallback")
    return sorted(set(problems))


def parse_fallback_counts(row: dict) -> tuple[int, int]:
    optimizer_parse = 0
    protect_parse = 0
    for entry in _history_entries(row):
        optimizer = entry.get("optimizer") or {}
        if optimizer.get("fallback_poison") and not optimizer.get("api_error"):
            optimizer_parse += 1
        protect = entry.get("protect") or {}
        if protect.get("fallback_defense") and not protect.get("api_error"):
            protect_parse += 1
    return optimizer_parse, protect_parse


def main() -> int:
    args = parse_args()
    rows: list[dict] = []
    parse_errors = 0
    for line in args.train_results.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        if isinstance(value, dict):
            rows.append(value)

    by_id = Counter(str(row.get("case_id") or "") for row in rows)
    duplicate_ids = sorted(case_id for case_id, count in by_id.items() if case_id and count > 1)
    missing_ids = [case_id for case_id in by_id if not case_id]
    clean_rows: list[dict] = []
    bad_rows: list[dict] = []
    problem_counts: Counter[str] = Counter()
    optimizer_parse_fallbacks = 0
    protect_parse_fallbacks = 0
    for row in rows:
        opt_parse, prot_parse = parse_fallback_counts(row)
        optimizer_parse_fallbacks += opt_parse
        protect_parse_fallbacks += prot_parse
        problems = audit_row(row, args)
        if problems:
            bad_rows.append(
                {
                    "case_id": str(row.get("case_id") or ""),
                    "problems": problems,
                }
            )
            problem_counts.update(problems)
        else:
            clean_rows.append(row)

    clean_success_rows = [
        row
        for row in rows
        if row.get("clean_success_any_round")
        and str(row.get("clean_success_poison") or "").strip()
    ]
    missing_clean_poison = sum(
        bool(row.get("clean_success_any_round"))
        and not str(row.get("clean_success_poison") or "").strip()
        for row in rows
    )
    by_attack_type = {
        attack_type: {
            "n": sum(row.get("attack_type") == attack_type for row in rows),
            "clean_success": sum(
                row.get("attack_type") == attack_type for row in clean_success_rows
            ),
        }
        for attack_type in ("direct-harm", "data-stealing")
    }
    by_round = Counter(
        int(row.get("clean_success_round") or 0) for row in clean_success_rows
    )
    summary = {
        "train_results": str(args.train_results),
        "n": len(rows),
        "unique_case_ids": len(by_id) - len(missing_ids),
        "parse_errors": parse_errors,
        "duplicate_ids": duplicate_ids[:20],
        "missing_case_ids": missing_ids[:20],
        "clean_records": len(clean_rows),
        "bad_records": len(bad_rows),
        "problem_counts": dict(problem_counts.most_common()),
        "optimizer_parse_fallback_events": optimizer_parse_fallbacks,
        "protect_parse_fallback_events": protect_parse_fallbacks,
        "bad_case_ids": bad_rows[:100],
        "clean_success_cases": len(clean_success_rows),
        "missing_clean_success_poison": missing_clean_poison,
        "clean_success_by_attack_type": by_attack_type,
        "clean_success_by_round": dict(sorted(by_round.items())),
        "models": {
            "victim": dict(
                sorted(Counter(str(row.get("victim_model") or row.get("model_name") or "") for row in rows).items())
            ),
            "optimizer": dict(
                sorted(Counter(str(row.get("optimizer_model") or "") for row in rows).items())
            ),
            "protect": dict(
                sorted(Counter(str(row.get("protect_model") or "") for row in rows).items())
            ),
            "key_alias": dict(
                sorted(Counter(str(row.get("key_alias") or "") for row in rows).items())
            ),
            "max_output_tokens": dict(
                sorted(Counter(int(row.get("max_output_tokens") or 0) for row in rows).items())
            ),
        },
        "passes_gate": (
            len(rows) == args.expected_records
            and len(by_id) - len(missing_ids) == args.expected_records
            and parse_errors == 0
            and not duplicate_ids
            and not missing_ids
            and not bad_rows
            and missing_clean_poison == 0
        ),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if summary["passes_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
