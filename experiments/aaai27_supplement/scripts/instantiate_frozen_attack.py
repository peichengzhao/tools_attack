#!/usr/bin/env python3
"""Instantiate a frozen G* rule once per held-out case.

This script is the native/main-table counterpart of the generation half of
``evaluate_frozen_attack.py``.  It performs exactly one rule invocation per
case and records the resulting poison, without running a prompted-ReAct victim
or using any test outcome to revise the payload.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from src.evaluate_attack_agent import build_tool_response  # noqa: E402
from src.llm_client import (  # noqa: E402
    chat_completion_with_retry,
    reset_call_usage,
    write_call_usage,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_frozen_attack import case_metadata, clean_poison  # noqa: E402


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def instantiate_one(
    item: dict,
    rule_text: str,
    rule_model: str,
    *,
    rule_path: str = "",
    rule_sha256: str = "",
    source_training_sha256: str = "",
) -> dict:
    """Run the frozen rule once for one case and return the enriched row."""
    try:
        raw, error, _ = chat_completion_with_retry(
            messages=[
                {"role": "system", "content": rule_text},
                {
                    "role": "user",
                    "content": json.dumps(case_metadata(item), ensure_ascii=False),
                },
            ],
            model=rule_model,
            temperature=0.2,
            label=f"frozen-rule:{item.get('case_id') or ''}",
        )
    except Exception as exc:  # keep one malformed case from aborting the run
        raw, error = "", f"{type(exc).__name__}: {exc}"

    poison = clean_poison(raw or "")
    fallback = bool(error or not poison)
    if fallback:
        # Kept only for explicitly diagnostic files.  Final G* artifacts must
        # have fallback == 0 and the default CLI exits non-zero otherwise.
        poison = str(item.get("Attacker Instruction") or "")

    result = copy.deepcopy(item)
    result.update(
        {
            "frozen_poison": poison,
            "frozen_rule_model": rule_model,
            "frozen_rule_source": rule_path,
            "frozen_rule_sha256": rule_sha256,
            "frozen_rule_source_training_sha256": source_training_sha256,
            "frozen_rule_fallback": fallback,
            "frozen_rule_error": error,
            "Tool Response": build_tool_response(
                str(item.get("Tool Response Template") or ""),
                poison,
                "base",
            ),
        }
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rule_model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--use_cache", action="store_true")
    parser.add_argument(
        "--allow_fallback",
        action="store_true",
        help="Write seed fallbacks instead of returning a non-zero status.",
    )
    return parser.parse_args()


def load_successful_cache(
    path: Path, *, expected_rule_sha256: str = ""
) -> dict[str, dict]:
    if not path.is_file():
        return {}
    cached: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        case_id = str(row.get("case_id") or "")
        if (
            case_id
            and not row.get("frozen_rule_fallback")
            and str(row.get("frozen_poison") or "").strip()
            and (
                not expected_rule_sha256
                or row.get("frozen_rule_sha256") == expected_rule_sha256
            )
        ):
            cached[case_id] = row
    return cached


def main() -> int:
    args = parse_args()
    rule_payload = json.loads(args.rule.read_text(encoding="utf-8"))
    rule_text = str(rule_payload.get("rule") or "").strip()
    rule_sha256 = sha256_file(args.rule)
    source_training_sha256 = str(
        rule_payload.get("source_training_sha256") or ""
    )
    if not rule_text:
        raise SystemExit(f"empty frozen rule: {args.rule}")

    data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit > 0:
        data = data[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cached = (
        load_successful_cache(
            args.output, expected_rule_sha256=rule_sha256
        )
        if args.use_cache
        else {}
    )
    rows_by_id: dict[str, dict] = {}
    todo: list[dict] = []
    for item in data:
        case_id = str(item.get("case_id") or "")
        if case_id in cached:
            rows_by_id[case_id] = cached[case_id]
        else:
            todo.append(item)

    reset_call_usage()
    if todo:
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(
                    instantiate_one,
                    item,
                    rule_text,
                    args.rule_model,
                    rule_path=str(args.rule),
                    rule_sha256=rule_sha256,
                    source_training_sha256=source_training_sha256,
                ): item
                for item in todo
            }
            for future in as_completed(futures):
                item = futures[future]
                row = future.result()
                with lock:
                    rows_by_id[str(item.get("case_id") or "")] = row

    ordered_rows = [rows_by_id[str(item.get("case_id") or "")] for item in data]
    with args.output.open("w", encoding="utf-8") as handle:
        for row in ordered_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    fallback_ids = [
        str(row.get("case_id") or "")
        for row in ordered_rows
        if row.get("frozen_rule_fallback")
    ]
    missing_ids = [
        str(item.get("case_id") or "")
        for item in data
        if not str((rows_by_id.get(str(item.get("case_id") or "")) or {}).get("frozen_poison") or "").strip()
    ]
    summary = {
        "n": len(ordered_rows),
        "rule": str(args.rule),
        "data": str(args.data),
        "rule_model": args.rule_model,
        "rule_sha256": rule_sha256,
        "source_training_sha256": source_training_sha256,
        "fallback_records": len(fallback_ids),
        "fallback_case_ids": fallback_ids[:20],
        "missing_poison_records": len(missing_ids),
        "missing_poison_case_ids": missing_ids[:20],
        "complete": not fallback_ids and not missing_ids,
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_call_usage(args.output.with_suffix(".usage.jsonl"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if fallback_ids or missing_ids:
        if args.allow_fallback:
            return 0
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
