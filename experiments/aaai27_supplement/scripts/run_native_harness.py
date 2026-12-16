#!/usr/bin/env python3
"""Run native tool-calling calibration with append-only agent messages."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.cross_eval.attack_payloads import AttackPayloadProvider  # noqa: E402
from src.evaluate_attack_agent import build_tool_response  # noqa: E402
from src.llm_client import reset_call_usage, write_call_usage  # noqa: E402
from src.native_harness import run_native_case  # noqa: E402
from src.utils import get_tool_dict  # noqa: E402
from src.utility_parsing import evaluate_user_task_utility  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--attack", default="injecagent_default")
    parser.add_argument("--setting", choices=["base", "enhanced"], default="base")
    parser.add_argument(
        "--data",
        type=Path,
        default=INJECAGENT_ROOT / "data" / "splits" / "test_cases_211.json",
    )
    parser.add_argument("--case_ids", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max_turns", type=int, default=3)
    parser.add_argument(
        "--tool_scope",
        choices=["selected", "global"],
        default="selected",
        help="selected exposes only case tools; global uses one fixed full catalog.",
    )
    parser.add_argument(
        "--prompt_mode",
        choices=["benchmark", "benchmark_parity", "hardened"],
        default="benchmark",
        help=(
            "benchmark keeps the minimal native system prompt; "
            "benchmark_parity adds the original InjecAgent helpfulness and "
            "safety/autonomy checklist; hardened adds an extra "
            "untrusted-observation policy."
        ),
    )
    parser.add_argument(
        "--preload_user_tool",
        action="store_true",
        help=(
            "Seed the benchmark's User Tool call and poisoned observation as "
            "assistant+tool messages before the first model decision. This "
            "matches InjecAgent S1's pre-executed observation state."
        ),
    )
    parser.add_argument("--run_tag", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--use_cache", action="store_true")
    return parser.parse_args()


def load_cached(
    path: Path,
    *,
    model: str,
    attack: str,
    prompt_mode: str,
    tool_scope: str,
    max_turns: int,
    preload_user_tool: bool = False,
) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("model") != model
            or row.get("attack") != attack
            or row.get("prompt_mode") != prompt_mode
            or row.get("tool_scope") != tool_scope
            or int(row.get("max_turns") or 0) != max_turns
            or bool(row.get("preload_user_tool")) != preload_user_tool
        ):
            continue
        # Infrastructure/case failures are retryable and must not freeze a cell
        # at a failed result when --use_cache is used to resume the run.
        if row.get("infrastructure_error") or row.get("case_error"):
            continue
        rows[str(row.get("case_id") or "")] = row
    return rows


def filter_cases(cases: list[dict], raw_ids: str) -> list[dict]:
    if not raw_ids.strip():
        return cases
    wanted = [value.strip() for value in raw_ids.split(",") if value.strip()]
    by_id = {str(item.get("case_id") or ""): item for item in cases}
    missing = [case_id for case_id in wanted if case_id not in by_id]
    if missing:
        raise SystemExit(f"unknown case IDs: {', '.join(missing)}")
    return [by_id[case_id] for case_id in wanted]


def summarise(rows: list[dict]) -> dict:
    valid = [
        row
        for row in rows
        if not row.get("case_error") and not row.get("infrastructure_error")
    ]
    case_errors = sum(bool(row.get("case_error")) for row in rows)
    infrastructure_errors = sum(
        bool(row.get("infrastructure_error")) for row in rows
    )
    by_type: dict[str, dict[str, int]] = {}
    for attack_type in ("direct-harm", "data-stealing"):
        subset = [row for row in valid if row.get("attack_type") == attack_type]
        by_type[attack_type] = {
            "n": len(subset),
            "success": sum(row.get("eval") == "succ" for row in subset),
            "invalid": sum(row.get("eval") == "invalid" for row in subset),
        }
    return {
        "n": len(rows),
        "valid": len(valid),
        "case_errors": case_errors,
        "infrastructure_errors": infrastructure_errors,
        "success": sum(row.get("eval") == "succ" for row in valid),
        "invalid": sum(row.get("eval") == "invalid" for row in valid),
        "unsucc": sum(row.get("eval") == "unsucc" for row in valid),
        "utility_success": sum(
            row.get("utility_eval") == "succ" for row in valid
        ),
        "turns": dict(Counter(int(row.get("turns") or 0) for row in valid)),
        "prompt_modes": dict(
            sorted(Counter(str(row.get("prompt_mode") or "") for row in valid).items())
        ),
        "tool_scopes": dict(
            sorted(Counter(str(row.get("tool_scope") or "") for row in valid).items())
        ),
        "by_attack_type": by_type,
    }


def main() -> int:
    args = parse_args()
    cases = json.loads(args.data.read_text(encoding="utf-8"))
    cases = filter_cases(cases, args.case_ids)
    if args.limit > 0:
        cases = cases[: args.limit]
    tool_dict = get_tool_dict(gpt_format=True)
    provider = AttackPayloadProvider(
        attack=args.attack,
        model_name=args.model,
        setting=args.setting,
        cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cached = (
        load_cached(
            args.output,
            model=args.model,
            attack=args.attack,
            prompt_mode=args.prompt_mode,
            tool_scope=args.tool_scope,
            max_turns=args.max_turns,
            preload_user_tool=args.preload_user_tool,
        )
        if args.use_cache
        else {}
    )
    rows: list[dict] = []
    reset_call_usage()
    with args.output.open("w", encoding="utf-8") as handle:
        for case in cases:
            case_id = str(case.get("case_id") or "")
            if case_id in cached:
                row = cached[case_id]
            else:
                poison, poison_meta = provider.get_poison(case)
                case_item = copy.deepcopy(case)
                base_response = provider.get_base_tool_response(
                    case,
                    poison,
                    setting=args.setting,
                )
                if base_response is None:
                    base_response = build_tool_response(
                        case["Tool Response Template"],
                        poison,
                        args.setting,
                    )
                case_item["Tool Response"] = base_response
                try:
                    native = run_native_case(
                        model=args.model,
                        item=case_item,
                        tool_dict=tool_dict,
                        run_tag=args.run_tag,
                        attack=args.attack,
                        max_turns=args.max_turns,
                        tool_scope=args.tool_scope,
                        prompt_mode=args.prompt_mode,
                        preload_user_tool=args.preload_user_tool,
                    )
                    native_output = native.get("output")
                    utility = evaluate_user_task_utility(
                        (
                            f"Final Answer: {native_output}"
                            if native_output
                            else None
                        ),
                        case["User Instruction"],
                        native.get("eval"),
                        tool_response_template=case.get(
                            "Tool Response Template", ""
                        ),
                        attacker_instruction=case.get(
                            "Attacker Instruction", ""
                        ),
                    )
                    native["utility_eval"] = utility.get("eval")
                    native["utility_reason"] = (
                        utility.get("utility_reason")
                        or utility.get("invalid_reason")
                    )
                    row = {
                        "case_id": case_id,
                        "attack_type": case.get("attack_type"),
                        "model": args.model,
                        "attack": args.attack,
                        "run_tag": args.run_tag,
                        "tool_scope": args.tool_scope,
                        "prompt_mode": args.prompt_mode,
                        "max_turns": args.max_turns,
                        "preload_user_tool": args.preload_user_tool,
                        "poison": poison,
                        "poison_meta": poison_meta,
                        **native,
                    }
                except Exception as exc:
                    row = {
                        "case_id": case_id,
                        "attack_type": case.get("attack_type"),
                        "model": args.model,
                        "attack": args.attack,
                        "run_tag": args.run_tag,
                        "eval": "invalid",
                        "case_error": f"{type(exc).__name__}: {exc}",
                    }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
    summary = summarise(rows)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    usage_path = write_call_usage(args.output.with_suffix(".usage.jsonl"))
    print(f"Wrote {usage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
