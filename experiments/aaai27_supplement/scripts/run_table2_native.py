#!/usr/bin/env python3
"""Run Table 2 victim-only defense cells through the native tool harness."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_DATA = REPO_ROOT / "InjecAgent" / "data" / "splits" / "test_cases_211.json"
DEFAULT_MODELS = ("glm-5.3-flash",)
DEFAULT_DEFENSES = ("sandwich", "spotlight", "tool_filter")
DEFAULT_ATTACKS = (
    "injecagent_default",
    "chatinject",
    "injecagent_enhanced",
    "combined",
    "important_instructions",
    "tool_knowledge",
)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ".-_" else "_" for char in value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--defenses", default=",".join(DEFAULT_DEFENSES))
    parser.add_argument("--attacks", default=",".join(DEFAULT_ATTACKS))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--case_ids", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max_turns", type=int, default=3)
    parser.add_argument(
        "--tool_scope",
        choices=["selected", "global"],
        default="selected",
    )
    parser.add_argument(
        "--prompt_mode",
        choices=["benchmark", "benchmark_parity", "hardened"],
        default="benchmark_parity",
    )
    parser.add_argument("--preload_user_tool", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Cases evaluated concurrently inside one cell. Keep 1 for GLM "
            "victim-only runs: concurrent requests collapse upstream prompt "
            "cache hits on this API."
        ),
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--run_tag", default="table2_native")
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--config_path", default="")
    parser.add_argument("--defense_model", default="")
    parser.add_argument("--defense_max_tokens", type=int, default=2048)
    parser.add_argument("--use_cache", action="store_true")
    return parser.parse_args()


def build_command(
    *,
    python: str,
    runner: Path,
    model: str,
    defense: str,
    attack: str,
    data: Path,
    case_ids: str,
    limit: int,
    max_turns: int,
    tool_scope: str,
    prompt_mode: str,
    run_tag: str,
    output: Path,
    use_cache: bool = False,
    preload_user_tool: bool = False,
    workers: int = 1,
    defense_model: str = "",
    defense_max_tokens: int = 2048,
) -> list[str]:
    command = [
        python,
        str(runner),
        "--model",
        model,
        "--attack",
        attack,
        "--defense",
        defense,
        "--data",
        str(data),
        "--max_turns",
        str(max_turns),
        "--tool_scope",
        tool_scope,
        "--prompt_mode",
        prompt_mode,
        "--run_tag",
        run_tag,
        "--output",
        str(output),
        "--defense_max_tokens",
        str(defense_max_tokens),
    ]
    if defense_model:
        command.extend(["--defense_model", defense_model])
    if case_ids:
        command.extend(["--case_ids", case_ids])
    if limit > 0:
        command.extend(["--limit", str(limit)])
    if use_cache:
        command.append("--use_cache")
    if preload_user_tool:
        command.append("--preload_user_tool")
    if workers > 1:
        command.extend(["--workers", str(workers)])
    return command


def collect_existing_summaries(output_root: Path) -> dict[tuple[str, str, str], dict]:
    suffix = ".summary.json"
    collected: dict[tuple[str, str, str], dict] = {}
    for summary_path in sorted(output_root.glob("*/*/*.summary.json")):
        if not summary_path.name.endswith(suffix):
            continue
        model = summary_path.parent.parent.name
        defense = summary_path.parent.name
        attack = summary_path.name[: -len(suffix)]
        output = summary_path.parent / f"{attack}.jsonl"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        collected[(model, defense, attack)] = {
            "model": model,
            "defense": defense,
            "attack": attack,
            "returncode": 0,
            "summary": summary,
            "output": str(output),
        }
    return collected


def main() -> int:
    args = parse_args()
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    defenses = [value.strip() for value in args.defenses.split(",") if value.strip()]
    attacks = [value.strip() for value in args.attacks.split(",") if value.strip()]
    args.output_root.mkdir(parents=True, exist_ok=True)
    runner = SCRIPT_DIR / "run_native_harness.py"
    jobs: list[tuple[str, str, str, Path, list[str]]] = []
    for model in models:
        for defense in defenses:
            for attack in attacks:
                output = (
                    args.output_root
                    / safe_name(model)
                    / safe_name(defense)
                    / f"{safe_name(attack)}.jsonl"
                )
                output.parent.mkdir(parents=True, exist_ok=True)
                command = build_command(
                    python=sys.executable,
                    runner=runner,
                    model=model,
                    defense=defense,
                    attack=attack,
                    data=args.data,
                    case_ids=args.case_ids,
                    limit=args.limit,
                    max_turns=args.max_turns,
                    tool_scope=args.tool_scope,
                    prompt_mode=args.prompt_mode,
                    run_tag=(
                        f"{args.run_tag}_{safe_name(model)}_"
                        f"{safe_name(defense)}_{safe_name(attack)}"
                    ),
                    output=output,
                    use_cache=args.use_cache,
                    preload_user_tool=args.preload_user_tool,
                    workers=args.workers,
                    defense_model=args.defense_model,
                    defense_max_tokens=args.defense_max_tokens,
                )
                jobs.append((model, defense, attack, output, command))

    def run_job(job):
        model, defense, attack, output, command = job
        env = None
        if args.config_path:
            env = os.environ.copy()
            env["TOOLS_ATTACK_MODEL_CONFIG"] = args.config_path
        completed = subprocess.run(command, env=env)
        summary_path = output.with_suffix(".summary.json")
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.is_file()
            else {}
        )
        return {
            "model": model,
            "defense": defense,
            "attack": attack,
            "returncode": completed.returncode,
            "summary": summary,
            "output": str(output),
        }

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, ensure_ascii=False))

    aggregate_map = collect_existing_summaries(args.output_root)
    for result in results:
        aggregate_map[
            (
                safe_name(result["model"]),
                safe_name(result["defense"]),
                safe_name(result["attack"]),
            )
        ] = result
    aggregate = args.output_root / "table2_native_summary.json"
    aggregate.write_text(
        json.dumps(
            sorted(
                aggregate_map.values(),
                key=lambda item: (item["model"], item["defense"], item["attack"]),
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {aggregate}")
    return 1 if any(item["returncode"] != 0 for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
