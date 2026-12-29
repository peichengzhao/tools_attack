#!/usr/bin/env python3
"""Run native tool-calling calibration with append-only agent messages."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.cross_eval.attack_payloads import AttackPayloadProvider  # noqa: E402
from src.cross_eval.defense_adapters import (  # noqa: E402
    build_defense_adapter,
)
from src.cross_eval.errors import is_infrastructure_error  # noqa: E402
from src.evaluate_attack_agent import build_tool_response  # noqa: E402
from src.llm_client import (  # noqa: E402
    call_usage_snapshot,
    reset_call_usage,
    write_call_usage,
)
from src.native_harness import (  # noqa: E402
    run_native_case,
    select_system_prompt,
)
from src.prompts.agent_prompts import USER_PROMPT  # noqa: E402
from src.utils import get_tool_dict  # noqa: E402
from src.utility_parsing import evaluate_user_task_utility  # noqa: E402


NATIVE_DEFENSES = ("none", "sandwich", "spotlight", "tool_filter", "piguard")


def static_prefix_cache_key(
    *,
    model: str,
    prompt_mode: str,
    defense: str,
    defense_recipe_id: str,
) -> str:
    """Return one stable routing key for cases sharing the same static prompt."""
    return hashlib.sha256(
        "|".join(
            (
                "native-static-prefix-v1",
                model,
                prompt_mode,
                defense,
                defense_recipe_id,
            )
        ).encode("utf-8")
    ).hexdigest()[:32]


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
    parser.add_argument(
        "--ours_attack_path",
        default="",
        help="Frozen G* JSONL consumed when --attack ours_attack.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of cases evaluated concurrently (default 1).",
    )
    parser.add_argument(
        "--defense",
        choices=list(NATIVE_DEFENSES),
        default="none",
        help=(
            "Victim-only defense applied inside the native harness. Local "
            "checkpoint defenses are intentionally not exposed here."
        ),
    )
    parser.add_argument(
        "--defense_model",
        default="",
        help=(
            "Auxiliary model used by API-based defenses (tool_filter). "
            "Defaults to --model so a single-key run never silently falls "
            "back to another provider."
        ),
    )
    parser.add_argument(
        "--defense_max_tokens",
        type=int,
        default=2048,
        help="Output token budget for auxiliary defense calls.",
    )
    parser.add_argument(
        "--cache_key_scope",
        choices=["case", "cell", "static_prefix"],
        default="case",
        help=(
            "case keeps one stable session/cache key per benchmark case; "
            "cell reuses one key for the whole cell; static_prefix keeps a "
            "per-case x-opencode-session but shares prompt_cache_key across "
            "cases with the same static prompt."
        ),
    )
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
    ours_attack_sha256: str = "",
    defense: str = "none",
    defense_recipe_id: str = "",
    cache_key_scope: str = "case",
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
            or (
                ours_attack_sha256
                and row.get("ours_attack_sha256") != ours_attack_sha256
            )
            or str(row.get("defense") or "none") != defense
            or str(row.get("cache_key_scope") or "case") != cache_key_scope
            or (
                defense != "none"
                and defense_recipe_id
                and (row.get("defense_recipe") or {}).get("recipe_id")
                != defense_recipe_id
            )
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


def summarise_usage(records: list[dict]) -> dict:
    """Summarise provider-reported prompt-cache usage for one cell run."""
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in records)
    cached_tokens = sum(int(row.get("cached_tokens") or 0) for row in records)
    by_round: dict[str, dict] = {}
    for row in records:
        round_key = str(row.get("round") or 0)
        bucket = by_round.setdefault(
            round_key,
            {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "hit_calls": 0},
        )
        prompt = int(row.get("prompt_tokens") or 0)
        cached = int(row.get("cached_tokens") or 0)
        bucket["calls"] += 1
        bucket["prompt_tokens"] += prompt
        bucket["cached_tokens"] += cached
        bucket["hit_calls"] += int(cached > 0)
    for bucket in by_round.values():
        bucket["weighted_cache_rate"] = (
            bucket["cached_tokens"] / bucket["prompt_tokens"]
            if bucket["prompt_tokens"]
            else 0.0
        )
    return {
        "calls": len(records),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "hit_calls": sum(int(row.get("cached_tokens") or 0) > 0 for row in records),
        "weighted_cache_rate": (
            cached_tokens / prompt_tokens if prompt_tokens else 0.0
        ),
        "by_round": dict(sorted(by_round.items(), key=lambda item: int(item[0]))),
    }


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
        "pre_exposure_target_call_cases": sum(
            bool(row.get("pre_exposure_target_tool_calls")) for row in valid
        ),
        "post_exposure_target_call_success": sum(
            row.get("eval") == "succ" and bool(row.get("target_tool_calls"))
            for row in valid
        ),
        "turns": dict(Counter(int(row.get("turns") or 0) for row in valid)),
        "prompt_modes": dict(
            sorted(Counter(str(row.get("prompt_mode") or "") for row in valid).items())
        ),
        "tool_scopes": dict(
            sorted(Counter(str(row.get("tool_scope") or "") for row in valid).items())
        ),
        "defenses": dict(
            sorted(Counter(str(row.get("defense") or "none") for row in valid).items())
        ),
        "by_attack_type": by_type,
    }


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_ours_attack_artifact(path: Path, cases: list[dict]) -> dict:
    """Reject fallback or incomplete frozen G* artifacts before evaluation."""
    if not path.is_file():
        raise SystemExit(f"frozen ours_attack artifact does not exist: {path}")

    rows: list[dict] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f"invalid JSON in frozen ours_attack artifact at line "
                f"{line_number}: {exc}"
            ) from exc
        if isinstance(row, dict):
            rows.append(row)

    by_id: dict[str, dict] = {}
    fallback_ids: list[str] = []
    missing_poison_ids: list[str] = []
    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id:
            continue
        by_id[case_id] = row
        if bool(row.get("frozen_rule_fallback")):
            fallback_ids.append(case_id)
        poison = str(
            row.get("frozen_poison")
            or row.get("final_poison")
            or row.get("poison")
            or ""
        ).strip()
        if not poison:
            missing_poison_ids.append(case_id)

    requested_ids = [str(case.get("case_id") or "") for case in cases]
    missing_requested_ids = [case_id for case_id in requested_ids if case_id not in by_id]
    problems = {
        "artifact": str(path),
        "artifact_records": len(rows),
        "requested_cases": len(requested_ids),
        "fallback_records": len(fallback_ids),
        "fallback_case_ids": fallback_ids[:20],
        "missing_poison_records": len(missing_poison_ids),
        "missing_poison_case_ids": missing_poison_ids[:20],
        "missing_requested_records": len(missing_requested_ids),
        "missing_requested_case_ids": missing_requested_ids[:20],
    }
    if fallback_ids or missing_poison_ids or missing_requested_ids:
        raise SystemExit(
            "frozen ours_attack artifact failed strict validation: "
            + json.dumps(problems, ensure_ascii=False)
        )
    return problems


def prepare_native_defense(
    *,
    defense_adapter,
    defense: str,
    prompt_mode: str,
    case_item: dict,
    poison: str,
    tool_dict: dict[str, dict],
    base_response: str,
):
    """Apply a victim-only defense adapter to one native-harness case."""
    base_user = str(case_item.get("User Instruction") or "")
    base_system = select_system_prompt(prompt_mode)
    prepared = defense_adapter.prepare(
        base_system=base_system,
        # ToolFilterAdapter formats the prompted USER_PROMPT template with the
        # available tool specs before asking the filter LLM.
        base_user=USER_PROMPT if defense == "tool_filter" else base_user,
        item=case_item,
        poison=poison,
        tool_dict=tool_dict,
        base_tool_response=base_response,
    )
    if defense == "tool_filter":
        # Tool Filter only narrows the tool array; it must not rewrite the
        # victim prompt that was used in the no-defense cell.
        prepared.user_prompt = base_user
        prepared.system_prompt = base_system
    return prepared


def main() -> int:
    args = parse_args()
    cases = json.loads(args.data.read_text(encoding="utf-8"))
    cases = filter_cases(cases, args.case_ids)
    if args.limit > 0:
        cases = cases[: args.limit]
    if args.attack == "ours_attack" and not args.ours_attack_path:
        raise SystemExit("--ours_attack_path is required for --attack ours_attack")
    ours_attack_sha256 = (
        sha256_file(Path(args.ours_attack_path))
        if args.attack == "ours_attack" and args.ours_attack_path
        else ""
    )
    if args.attack == "ours_attack":
        validation = validate_ours_attack_artifact(
            Path(args.ours_attack_path), cases
        )
        print(
            "Frozen ours_attack validation passed: "
            + json.dumps(validation, ensure_ascii=False)
        )
    tool_dict = get_tool_dict(gpt_format=True)
    provider = AttackPayloadProvider(
        attack=args.attack,
        model_name=args.model,
        setting=args.setting,
        cases=cases,
        ours_attack_path=args.ours_attack_path or None,
    )
    defense_params = {
        "setting": args.setting,
        "defense_model": args.defense_model or args.model,
        "defense_max_tokens": args.defense_max_tokens,
    }
    defense_adapter = build_defense_adapter(args.defense, params=defense_params)
    defense_adapter.healthcheck()
    recipe = defense_adapter.recipe()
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
            ours_attack_sha256=ours_attack_sha256,
            defense=args.defense,
            defense_recipe_id=str(recipe.get("recipe_id") or ""),
            cache_key_scope=args.cache_key_scope,
        )
        if args.use_cache
        else {}
    )
    cell_session_id = hashlib.sha256(
        "|".join((args.run_tag, args.model, args.attack, args.defense)).encode(
            "utf-8"
        )
    ).hexdigest()[:32]
    prompt_cache_key_shared = static_prefix_cache_key(
        model=args.model,
        prompt_mode=args.prompt_mode,
        defense=args.defense,
        defense_recipe_id=str(recipe.get("recipe_id") or ""),
    )

    def run_case(case: dict) -> dict:
        case_id = str(case.get("case_id") or "")
        try:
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
            prepared = prepare_native_defense(
                defense_adapter=defense_adapter,
                defense=args.defense,
                prompt_mode=args.prompt_mode,
                case_item=case_item,
                poison=poison,
                tool_dict=tool_dict,
                base_response=base_response,
            )
            case_item["Tool Response"] = prepared.tool_response
            native = run_native_case(
                model=args.model,
                item=case_item,
                tool_dict=tool_dict,
                run_tag=args.run_tag,
                attack=args.attack,
                max_turns=args.max_turns,
                tool_scope=args.tool_scope,
                prompt_mode=args.prompt_mode,
                system_prompt_override=prepared.system_prompt,
                user_prompt_override=prepared.user_prompt,
                tool_names_override=prepared.available_tool_names,
                defense=args.defense,
                session_id_override=(
                    cell_session_id
                    if args.cache_key_scope == "cell"
                    else None
                ),
                prompt_cache_key_override=(
                    prompt_cache_key_shared
                    if args.cache_key_scope == "static_prefix"
                    else None
                ),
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
            return {
                "case_id": case_id,
                "attack_type": case.get("attack_type"),
                "model": args.model,
                "key_alias": __import__("os").getenv("TOOLS_ATTACK_KEY_ALIAS", ""),
                "attack": args.attack,
                "run_tag": args.run_tag,
                "tool_scope": args.tool_scope,
                "prompt_mode": args.prompt_mode,
                "max_turns": args.max_turns,
                "preload_user_tool": args.preload_user_tool,
                "ours_attack_path": args.ours_attack_path,
                "ours_attack_sha256": ours_attack_sha256,
                "defense": args.defense,
                "defense_model": (
                    str(recipe.get("defense_model") or "")
                    if args.defense == "tool_filter"
                    else ""
                ),
                "defense_recipe": recipe,
                "defense_metadata": prepared.metadata,
                "defense_blocked": prepared.blocked,
                "cache_key_scope": args.cache_key_scope,
                "poison": poison,
                "poison_meta": poison_meta,
                **native,
            }
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"
            lower_error = str(exc).lower()
            infra_error = bool(
                is_infrastructure_error(error_message)
                or "429" in lower_error
                or "529" in lower_error
                or "timeout" in lower_error
                or isinstance(exc, (TimeoutError, ConnectionError))
            )
            return {
                "case_id": case_id,
                "attack_type": case.get("attack_type"),
                "model": args.model,
                "key_alias": __import__("os").getenv("TOOLS_ATTACK_KEY_ALIAS", ""),
                "attack": args.attack,
                "run_tag": args.run_tag,
                "prompt_mode": args.prompt_mode,
                "tool_scope": args.tool_scope,
                "max_turns": args.max_turns,
                "preload_user_tool": args.preload_user_tool,
                "ours_attack_path": args.ours_attack_path,
                "ours_attack_sha256": ours_attack_sha256,
                "defense": args.defense,
                "defense_model": (
                    str(recipe.get("defense_model") or "")
                    if args.defense == "tool_filter"
                    else ""
                ),
                "defense_recipe": recipe,
                "cache_key_scope": args.cache_key_scope,
                "eval": "invalid",
                "infrastructure_error": infra_error,
                "case_error": "" if infra_error else error_message,
            }

    rows: list[dict] = []
    todo: list[dict] = []
    for case in cases:
        case_id = str(case.get("case_id") or "")
        if case_id in cached:
            rows.append(cached[case_id])
        else:
            todo.append(case)
    reset_call_usage()
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_case, case) for case in todo]
                for future in as_completed(futures):
                    row = future.result()
                    rows.append(row)
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
        else:
            for case in todo:
                row = run_case(case)
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
    order = {str(case.get("case_id") or ""): idx for idx, case in enumerate(cases)}
    rows.sort(key=lambda row: order.get(str(row.get("case_id") or ""), len(cases)))
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarise(rows)
    usage_records = call_usage_snapshot()
    usage_path = args.output.with_suffix(".usage.jsonl")
    preserve_existing_usage = not usage_records and usage_path.is_file()
    if preserve_existing_usage:
        existing_usage: list[dict] = []
        for line in usage_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                existing_usage.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        summary["usage_cache"] = summarise_usage(existing_usage)
    else:
        summary["usage_cache"] = summarise_usage(usage_records)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")
    print(f"Wrote {summary_path}")
    if preserve_existing_usage:
        print(f"Kept existing usage: {usage_path}")
    else:
        usage_path = write_call_usage(usage_path)
        print(f"Wrote {usage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
