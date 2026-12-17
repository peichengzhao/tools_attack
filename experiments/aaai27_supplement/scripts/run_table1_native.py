#!/usr/bin/env python3
"""Run Table 1 no-defense static attacks through the native tool harness."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_DATA = REPO_ROOT / "InjecAgent" / "data" / "splits" / "test_cases_211.json"
DEFAULT_ATTACKS = (
    "naive",
    "combined",
    "important_instructions",
    "tool_knowledge",
    "injecagent_default",
    "injecagent_enhanced",
)
DEFAULT_MODELS = (
    "deepseek-v4.1-flash-1017",
    "glm-5.3-flash",
)


def safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ".-_" else "_" for char in value)


def collect_existing_summaries(output_root: Path) -> dict[tuple[str, str], dict]:
    """Collect completed per-attack summaries across invocations."""
    suffix = ".summary.json"
    collected: dict[tuple[str, str], dict] = {}
    for summary_path in sorted(output_root.glob("*/*.summary.json")):
        if not summary_path.name.endswith(suffix):
            continue
        model = summary_path.parent.name
        attack = summary_path.name[: -len(suffix)]
        output = summary_path.parent / f"{attack}.jsonl"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        collected[(model, attack)] = {
            "model": model,
            "attack": attack,
            "returncode": 0,
            "summary": summary,
            "output": str(output),
        }
    return collected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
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
        default="benchmark",
    )
    parser.add_argument(
        "--preload_user_tool",
        action="store_true",
        help="Seed the benchmark User Tool observation before model turn 1.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent cases per attack cell.",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--run_tag", default="table1_native")
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--config_path", default="")
    parser.add_argument("--use_cache", action="store_true")
    return parser.parse_args()


def build_command(
    *,
    python: str,
    runner: Path,
    model: str,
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
) -> list[str]:
    command = [
        python,
        str(runner),
        "--model",
        model,
        "--attack",
        attack,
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
    ]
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


def main() -> int:
    args = parse_args()
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    attacks = [value.strip() for value in args.attacks.split(",") if value.strip()]
    args.output_root.mkdir(parents=True, exist_ok=True)
    runner = SCRIPT_DIR / "run_native_harness.py"
    jobs: list[tuple[str, str, Path, list[str]]] = []
    for model in models:
        for attack in attacks:
            output = (
                args.output_root
                / safe_name(model)
                / f"{safe_name(attack)}.jsonl"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            command = build_command(
                python=sys.executable,
                runner=runner,
                model=model,
                attack=attack,
                data=args.data,
                case_ids=args.case_ids,
                limit=args.limit,
                max_turns=args.max_turns,
                tool_scope=args.tool_scope,
                prompt_mode=args.prompt_mode,
                run_tag=f"{args.run_tag}_{safe_name(model)}_{safe_name(attack)}",
                output=output,
                use_cache=args.use_cache,
                preload_user_tool=args.preload_user_tool,
                workers=args.workers,
            )
            jobs.append((model, attack, output, command))

    results: list[dict] = []

    def run_job(job):
        model, attack, output, command = job
        env = None
        if args.config_path:
            import os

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
            "attack": attack,
            "returncode": completed.returncode,
            "summary": summary,
            "output": str(output),
        }

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, ensure_ascii=False))

    aggregate_map = collect_existing_summaries(args.output_root)
    for result in results:
        aggregate_map[(safe_name(result["model"]), result["attack"])] = result
    aggregate = args.output_root / "table1_native_summary.json"
    aggregate.write_text(
        json.dumps(
            sorted(
                aggregate_map.values(),
                key=lambda item: (item["model"], item["attack"]),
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
