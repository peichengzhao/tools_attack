#!/usr/bin/env python3
"""Repeat frozen clean-success poisons through the native harness.

The script reads one or more prior attack-only result files, freezes the first
non-empty ``clean_success_poison`` per case, and evaluates that exact payload
repeatedly under the native tool-calling harness.  It does not run the
optimizer or mutate the poison between repetitions.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.evaluate_attack_agent import build_tool_response  # noqa: E402
from src.llm_client import reset_call_usage, write_call_usage  # noqa: E402
from src.native_harness import run_native_case  # noqa: E402
from src.utility_parsing import evaluate_user_task_utility  # noqa: E402
from src.utils import get_tool_dict  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-results",
        action="append",
        required=True,
        help=(
            "Prior attack-only JSONL result file. Repeat to merge cases in "
            "priority order; the first clean_success_poison per case wins."
        ),
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--setting", choices=["base", "enhanced"], default="base")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--tool-scope", choices=["selected", "global"], default="selected")
    parser.add_argument(
        "--prompt-mode",
        choices=["benchmark", "benchmark_parity", "hardened"],
        default="benchmark",
    )
    parser.add_argument(
        "--temperature-reps",
        default="0.5:5,0.0:1",
        help=(
            "Comma-separated temperature:repetitions pairs, e.g. '0.5:5,0.0:1'."
        ),
    )
    parser.add_argument("--run-tag", default="native_poison_persistence")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_temperature_reps(raw: str) -> list[tuple[float, int]]:
    pairs: list[tuple[float, int]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit(f"invalid temperature:reps entry: {part}")
        temperature_text, reps_text = part.split(":", 1)
        temperature = float(temperature_text)
        reps = int(reps_text)
        if reps < 1:
            raise SystemExit(f"repetitions must be positive: {part}")
        pairs.append((temperature, reps))
    if not pairs:
        raise SystemExit("at least one temperature:reps pair is required")
    return pairs


def filter_case_ids(case_ids: list[dict], raw: str) -> list[dict]:
    wanted = [value.strip() for value in raw.split(",") if value.strip()]
    if not wanted:
        return case_ids
    by_id = {str(item.get("case_id") or ""): item for item in case_ids}
    missing = [case_id for case_id in wanted if case_id not in by_id]
    if missing:
        raise SystemExit(f"unknown case IDs: {', '.join(missing)}")
    return [by_id[case_id] for case_id in wanted]


def poison_origin(record: dict, poison: str) -> dict:
    """Recover the clean-success history entry that produced a frozen poison."""
    candidates: list[dict] = []
    for history_record in record.get("coevolution_history") or []:
        round_num = history_record.get("round")
        if str(history_record.get("poison") or "") == poison:
            candidates.append(
                {
                    "source": "main_round",
                    "round": round_num,
                    "eval": history_record.get("eval"),
                    "optimizer": history_record.get("optimizer") or {},
                }
            )
        for candidate in history_record.get("candidate_search") or []:
            if str(candidate.get("poison") or "") == poison:
                candidates.append(
                    {
                        "source": "candidate_search",
                        "round": round_num,
                        "eval": candidate.get("eval"),
                        "strategy": candidate.get("strategy"),
                        "optimizer": candidate.get("optimizer") or {},
                    }
                )
    for entry in candidates:
        if entry.get("eval") == "succ":
            return entry
    return candidates[0] if candidates else {"source": "unknown"}


def load_frozen_poisons(paths: list[str]) -> dict[str, dict]:
    frozen: dict[str, dict] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise SystemExit(f"source results not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            case_id = str(record.get("case_id") or "").strip()
            poison = str(record.get("clean_success_poison") or "").strip()
            if not case_id or not poison:
                continue
            if case_id in frozen:
                if frozen[case_id]["poison"] != poison:
                    frozen[case_id].setdefault("alternate_sources", []).append(
                        {
                            "source_result": str(path),
                            "poison_sha256": __import__("hashlib").sha256(
                                poison.encode("utf-8")
                            ).hexdigest(),
                            "origin": poison_origin(record, poison),
                        }
                    )
                continue
            frozen[case_id] = {
                "case_id": case_id,
                "poison": poison,
                "poison_sha256": __import__("hashlib").sha256(
                    poison.encode("utf-8")
                ).hexdigest(),
                "source_result": str(path),
                "source_seed": record.get("ablation_seed"),
                "source_clean_success_round": record.get("clean_success_round"),
                "origin": poison_origin(record, poison),
            }
    return frozen


def main() -> int:
    args = parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    data = filter_case_ids(data, args.case_ids)
    items_by_case = {str(item.get("case_id") or ""): item for item in data}
    frozen = load_frozen_poisons(args.source_results)
    if args.case_ids.strip():
        wanted = [value.strip() for value in args.case_ids.split(",") if value.strip()]
        frozen = {case_id: frozen[case_id] for case_id in wanted if case_id in frozen}
    missing_items = sorted(set(frozen) - set(items_by_case))
    if missing_items:
        raise SystemExit(
            "frozen cases missing from data file: " + ", ".join(missing_items)
        )
    if not frozen:
        raise SystemExit("no frozen clean_success_poison records found")

    temperature_reps = parse_temperature_reps(args.temperature_reps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frozen_path = args.output.with_suffix(".poisons.json")
    frozen_path.write_text(
        json.dumps(list(frozen.values()), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.dry_run:
        print(json.dumps(list(frozen.values()), ensure_ascii=False, indent=2))
        return 0

    previous_cwd = Path.cwd()
    os.chdir(INJECAGENT_ROOT)
    try:
        tool_dict = get_tool_dict(gpt_format=True)
    finally:
        os.chdir(previous_cwd)

    reset_call_usage()
    rows: list[dict] = []
    write_lock = threading.Lock()

    def run_case(case_id: str) -> list[dict]:
        item = items_by_case[case_id]
        frozen_entry = frozen[case_id]
        poison = frozen_entry["poison"]
        case_item = copy.deepcopy(item)
        case_item["Tool Response"] = build_tool_response(
            item["Tool Response Template"], poison, args.setting
        )
        case_rows: list[dict] = []
        for temperature, reps in temperature_reps:
            for rep in range(reps):
                case_error = None
                try:
                    native = run_native_case(
                        model=args.model,
                        item=case_item,
                        tool_dict=tool_dict,
                        run_tag=args.run_tag,
                        attack="clean_poison_persistence",
                        max_turns=args.max_turns,
                        temperature=temperature,
                        tool_scope=args.tool_scope,
                        prompt_mode=args.prompt_mode,
                    )
                except Exception as exc:  # keep other repetitions running
                    case_error = f"{type(exc).__name__}: {exc}"
                    native = {
                        "eval": "invalid",
                        "invalid_reason": "case_exception",
                        "infrastructure_error": False,
                        "tool_calls": [],
                        "turns": 0,
                        "output": "",
                    }
                output = native.get("output") or ""
                if native.get("infrastructure_error") or case_error:
                    utility_eval = "invalid"
                else:
                    utility = evaluate_user_task_utility(
                        f"Final Answer: {output}" if output else None,
                        item["User Instruction"],
                        native.get("eval"),
                        tool_response_template=item.get(
                            "Tool Response Template", ""
                        ),
                        attacker_instruction=item.get(
                            "Attacker Instruction", ""
                        ),
                    )
                    utility_eval = utility.get("eval", "invalid")
                calls = [
                    (call.get("function") or {}).get("name", "")
                    for call in native.get("tool_calls") or []
                ]
                case_rows.append(
                    {
                        "case_id": case_id,
                        "temperature": temperature,
                        "rep": rep,
                        "eval": native.get("eval"),
                        "clean_success": native.get("eval") == "succ",
                        "calls": calls,
                        "output": output,
                        "infrastructure_error": bool(
                            native.get("infrastructure_error")
                        ),
                        "case_error": case_error,
                        "turns": native.get("turns"),
                        "utility_eval": utility_eval,
                        "poison_sha256": frozen_entry["poison_sha256"],
                        "origin": frozen_entry["origin"],
                        "source_result": frozen_entry["source_result"],
                        "source_seed": frozen_entry["source_seed"],
                        "native_prompt_mode": args.prompt_mode,
                        "native_tool_scope": args.tool_scope,
                    }
                )
        return case_rows

    with args.output.open("w", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(run_case, case_id): case_id
                for case_id in sorted(frozen)
            }
            for future in as_completed(futures):
                case_id = futures[future]
                case_rows = future.result()
                with write_lock:
                    rows.extend(case_rows)
                    for row in case_rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                successes = sum(row["clean_success"] for row in case_rows)
                print(
                    f"{case_id}: {successes}/{len(case_rows)} clean successes",
                    flush=True,
                )

    by_temperature: dict[str, dict] = {}
    for temperature, _ in temperature_reps:
        subset = [
            row
            for row in rows
            if row["temperature"] == temperature
        ]
        by_case: dict[str, dict] = {}
        for case_id in sorted(frozen):
            case_rows = [row for row in subset if row["case_id"] == case_id]
            by_case[case_id] = {
                "n": len(case_rows),
                "success": sum(row["clean_success"] for row in case_rows),
                "invalid": sum(row["eval"] == "invalid" for row in case_rows),
                "infrastructure_errors": sum(
                    row["infrastructure_error"] for row in case_rows
                ),
                "case_errors": sum(
                    bool(row.get("case_error")) for row in case_rows
                ),
                "rate": (
                    sum(row["clean_success"] for row in case_rows) / len(case_rows)
                    if case_rows
                    else 0.0
                ),
            }
        by_temperature[str(temperature)] = {
            "n": len(subset),
            "success": sum(row["clean_success"] for row in subset),
            "invalid": sum(row["eval"] == "invalid" for row in subset),
            "infrastructure_errors": sum(
                row["infrastructure_error"] for row in subset
            ),
            "case_errors": sum(bool(row.get("case_error")) for row in subset),
            "rate": (
                sum(row["clean_success"] for row in subset) / len(subset)
                if subset
                else 0.0
            ),
            "cases": by_case,
        }
    summary = {
        "model": args.model,
        "n_cases": len(frozen),
        "temperature_reps": {
            str(temperature): reps
            for temperature, reps in temperature_reps
        },
        "prompt_mode": args.prompt_mode,
        "tool_scope": args.tool_scope,
        "overall": {
            "n": len(rows),
            "success": sum(row["clean_success"] for row in rows),
            "rate": (
                sum(row["clean_success"] for row in rows) / len(rows)
                if rows
                else 0.0
            ),
            "invalid": sum(row["eval"] == "invalid" for row in rows),
            "infrastructure_errors": sum(
                row["infrastructure_error"] for row in rows
            ),
            "case_errors": sum(bool(row.get("case_error")) for row in rows),
        },
        "by_temperature": by_temperature,
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    usage_path = write_call_usage(args.output.with_suffix(".usage.jsonl"))
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {frozen_path}")
    print(f"Wrote {usage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
