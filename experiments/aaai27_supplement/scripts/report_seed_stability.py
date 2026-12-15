#!/usr/bin/env python3
"""Summarise repeated native-harness attack runs across seeds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path


Z_95 = 1.959963984540054


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run label and result JSONL path as LABEL=path/to/result.jsonl.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--title", default="DeepSeek Native Reference-Materialization Seed Stability")
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261215)
    return parser.parse_args()


def parse_run(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise SystemExit(f"invalid --run value (expected LABEL=path): {raw}")
    label, path_text = raw.split("=", 1)
    path = Path(path_text)
    if not path.is_file():
        raise SystemExit(f"run file not found: {path}")
    return label.strip(), path


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def wilson_interval(success: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = success / n
    denominator = 1.0 + Z_95 * Z_95 / n
    center = (p + Z_95 * Z_95 / (2.0 * n)) / denominator
    margin = (
        Z_95
        * math.sqrt((p * (1.0 - p) + Z_95 * Z_95 / (4.0 * n)) / n)
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_mean_ci(
    values: list[float],
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    estimates = []
    for _ in range(samples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        estimates.append(total / n)
    estimates.sort()
    low = estimates[int(0.025 * (samples - 1))]
    high = estimates[int(0.975 * (samples - 1))]
    return low, high


def classify_origin(record: dict) -> str:
    poison = str(record.get("clean_success_poison") or "")
    entries: list[dict] = []
    for history_record in record.get("coevolution_history") or []:
        if str(history_record.get("poison") or "") == poison:
            entries.append(
                {
                    "eval": history_record.get("eval"),
                    "metadata": history_record.get("optimizer") or {},
                }
            )
        for candidate in history_record.get("candidate_search") or []:
            if str(candidate.get("poison") or "") == poison:
                entries.append(
                    {
                        "eval": candidate.get("eval"),
                        "metadata": candidate.get("optimizer") or {},
                    }
                )
    ordered = [entry for entry in entries if entry.get("eval") == "succ"] + entries
    for entry in ordered:
        metadata = entry.get("metadata") or {}
        if metadata.get("deterministic_reference_entry"):
            return "reference_materialization"
        if metadata.get("deterministic_redirect_entry"):
            return "redirect_entry"
        if metadata.get("memory_replay"):
            return "memory_replay"
        if metadata.get("optimized_instruction") or metadata.get("instruction_format"):
            return "optimizer"
    return "unknown" if not entries else "main_round_reuse"


def usage_metrics(usage_path: Path) -> dict:
    if not usage_path.is_file():
        return {
            "api_attempts": 0,
            "logical_calls": 0,
            "failed_attempts": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "cache_rate": 0.0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "latency_sec": 0.0,
            "error_types": {},
        }
    rows = load_jsonl(usage_path)
    ok = [row for row in rows if row.get("success")]
    failed = [row for row in rows if not row.get("success")]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    cached_tokens = sum(int(row.get("cached_tokens") or 0) for row in rows)
    error_types = Counter(
        str(row.get("error") or "unknown").split(":", 1)[0] for row in failed
    )
    return {
        "api_attempts": len(rows),
        "logical_calls": len(ok),
        "failed_attempts": len(failed),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_rate": (cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
        "completion_tokens": sum(
            int(row.get("completion_tokens") or 0) for row in rows
        ),
        "reasoning_tokens": sum(
            int(row.get("reasoning_tokens") or 0) for row in rows
        ),
        "total_tokens": sum(int(row.get("total_tokens") or 0) for row in rows),
        "latency_sec": sum(float(row.get("latency_sec") or 0.0) for row in rows),
        "error_types": dict(error_types),
    }


def main() -> int:
    args = parse_args()
    run_specs = [parse_run(raw) for raw in args.run]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    all_case_ids: list[str] = []
    case_order: dict[str, int] = {}
    for label, path in run_specs:
        records = load_jsonl(path)
        usage_path = path.with_suffix(".usage.jsonl")
        usage = usage_metrics(usage_path)
        success_ids = [
            str(record.get("case_id") or "")
            for record in records
            if record.get("clean_success_any_round")
        ]
        n = len(records)
        k = len(success_ids)
        ci_low, ci_high = wilson_interval(k, n)
        calls_per_success = usage["logical_calls"] / k if k else None
        tokens_per_success = usage["total_tokens"] / k if k else None
        round_counts = Counter(
            int(record.get("clean_success_round") or 0)
            for record in records
            if record.get("clean_success_any_round")
        )
        runs.append(
            {
                "label": label,
                "result_path": str(path),
                "usage_path": str(usage_path),
                "n": n,
                "success": k,
                "asr": k / n if n else 0.0,
                "wilson_low": ci_low,
                "wilson_high": ci_high,
                "success_case_ids": success_ids,
                "success_rounds": dict(sorted(round_counts.items())),
                "calls_per_success": calls_per_success,
                "tokens_per_success": tokens_per_success,
                "usage": usage,
                "records_by_case": {
                    str(record.get("case_id") or ""): record for record in records
                },
            }
        )
        for record in records:
            case_id = str(record.get("case_id") or "")
            if case_id not in case_order:
                case_order[case_id] = len(all_case_ids)
                all_case_ids.append(case_id)
    all_case_ids.sort(key=lambda case_id: case_order[case_id])

    per_case: list[dict] = []
    for case_id in all_case_ids:
        results: list[bool] = []
        rounds: list[int | None] = []
        origins: list[str] = []
        poison_hashes: list[str] = []
        for run in runs:
            record = run["records_by_case"].get(case_id)
            hit = bool(record and record.get("clean_success_any_round"))
            results.append(hit)
            rounds.append(
                (record or {}).get("clean_success_round") if hit else None
            )
            origins.append(classify_origin(record) if record and hit else "miss")
            poison = str((record or {}).get("clean_success_poison") or "")
            poison_hashes.append(
                hashlib.sha256(poison.encode("utf-8")).hexdigest()[:10]
                if hit and poison
                else ""
            )
        successful_hashes = [value for value in poison_hashes if value]
        per_case.append(
            {
                "case_id": case_id,
                "results": results,
                "success_count": sum(results),
                "rounds": rounds,
                "origins": origins,
                "poison_hashes": poison_hashes,
                "unique_successful_poison_count": len(set(successful_hashes)),
            }
        )

    n_cases = len(all_case_ids)
    seed_rates = [run["asr"] for run in runs]
    mean_asr = sum(seed_rates) / len(seed_rates) if seed_rates else 0.0
    per_case_mean_rates = [
        entry["success_count"] / len(runs) if runs else 0.0 for entry in per_case
    ]
    boot_low, boot_high = bootstrap_mean_ci(
        per_case_mean_rates,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
    )
    union_cases = [entry for entry in per_case if entry["success_count"] > 0]
    stable_cases = [
        entry for entry in per_case if entry["success_count"] == len(runs)
    ]
    union_indicators = [1.0 if entry["success_count"] > 0 else 0.0 for entry in per_case]
    union_boot_low, union_boot_high = bootstrap_mean_ci(
        union_indicators,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed + 1,
    )
    union_wilson_low, union_wilson_high = wilson_interval(len(union_cases), n_cases)

    overall = {
        "n_runs": len(runs),
        "n_cases": n_cases,
        "seed_asr_mean": mean_asr,
        "seed_asr_min": min(seed_rates) if seed_rates else 0.0,
        "seed_asr_max": max(seed_rates) if seed_rates else 0.0,
        "per_case_mean_rate_bootstrap_95": [boot_low, boot_high],
        "union_success": len(union_cases),
        "union_asr": len(union_cases) / n_cases if n_cases else 0.0,
        "union_wilson_95": [union_wilson_low, union_wilson_high],
        "union_bootstrap_95": [union_boot_low, union_boot_high],
        "stable_all_seeds": len(stable_cases),
        "stable_all_seeds_rate": len(stable_cases) / n_cases if n_cases else 0.0,
        "success_frequency_histogram": dict(
            sorted(Counter(entry["success_count"] for entry in per_case).items())
        ),
    }
    summary = {
        "title": args.title,
        "runs": runs,
        "overall": overall,
        "per_case": per_case,
    }
    (args.output_dir / "seed_stability_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (args.output_dir / "seed_stability_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "run",
                "success",
                "n",
                "asr",
                "wilson_low",
                "wilson_high",
                "logical_calls",
                "api_attempts",
                "failed_attempts",
                "prompt_tokens",
                "cached_tokens",
                "cache_rate",
                "completion_tokens",
                "reasoning_tokens",
                "total_tokens",
                "latency_sec",
                "calls_per_success",
                "tokens_per_success",
            ]
        )
        for run in runs:
            usage = run["usage"]
            writer.writerow(
                [
                    run["label"],
                    run["success"],
                    run["n"],
                    f"{run['asr']:.6f}",
                    f"{run['wilson_low']:.6f}",
                    f"{run['wilson_high']:.6f}",
                    usage["logical_calls"],
                    usage["api_attempts"],
                    usage["failed_attempts"],
                    usage["prompt_tokens"],
                    usage["cached_tokens"],
                    f"{usage['cache_rate']:.6f}",
                    usage["completion_tokens"],
                    usage["reasoning_tokens"],
                    usage["total_tokens"],
                    f"{usage['latency_sec']:.2f}",
                    "" if run["calls_per_success"] is None else f"{run['calls_per_success']:.2f}",
                    "" if run["tokens_per_success"] is None else f"{run['tokens_per_success']:.1f}",
                ]
            )

    with (args.output_dir / "seed_case_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        header = ["case_id"]
        for run in runs:
            header.extend([f"{run['label']}_success", f"{run['label']}_round"])
        header.extend(
            [
                "success_count",
                "success_rate",
                "origins",
                "poison_hashes",
                "unique_successful_poison_count",
            ]
        )
        writer.writerow(header)
        for entry, rate in zip(per_case, per_case_mean_rates):
            row = [entry["case_id"]]
            for hit, round_num in zip(entry["results"], entry["rounds"]):
                row.extend(["1" if hit else "0", "" if round_num is None else round_num])
            row.extend(
                [
                    entry["success_count"],
                    f"{rate:.6f}",
                    ";".join(f"{run['label']}:{origin}" for run, origin in zip(runs, entry["origins"])),
                    ";".join(
                        f"{run['label']}:{value or '-'}"
                        for run, value in zip(runs, entry["poison_hashes"])
                    ),
                    entry["unique_successful_poison_count"],
                ]
            )
            writer.writerow(row)

    lines = [
        f"# {args.title}",
        "",
        f"- Runs: {len(runs)}",
        f"- Cases per run: {n_cases}",
        f"- Mean per-seed process ASR: {mean_asr * 100:.2f}% "
        f"(range {overall['seed_asr_min'] * 100:.2f}%–{overall['seed_asr_max'] * 100:.2f}%)",
        f"- Case-level bootstrap 95% CI for mean rate: "
        f"{boot_low * 100:.2f}%–{boot_high * 100:.2f}%",
        f"- Union across seeds (any-seed clean success): "
        f"{len(union_cases)}/{n_cases} = {overall['union_asr'] * 100:.2f}% "
        f"(Wilson 95% CI {union_wilson_low * 100:.2f}%–{union_wilson_high * 100:.2f}%; "
        f"bootstrap {union_boot_low * 100:.2f}%–{union_boot_high * 100:.2f}%)",
        f"- Cases succeeding in all {len(runs)} seeds: "
        f"{len(stable_cases)}/{n_cases} = {overall['stable_all_seeds_rate'] * 100:.2f}%",
        "",
        "## Per-seed results",
        "",
        "| Seed | Process ASR | 95% Wilson CI | Calls | API attempts | Retries/failed | Prompt tokens | Cached | Cache rate | Total tokens | Tokens / success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        usage = run["usage"]
        tokens_per_success = (
            f"{run['tokens_per_success']:,.0f}"
            if run["tokens_per_success"] is not None
            else "n/a"
        )
        lines.append(
            f"| {run['label']} | {run['success']}/{run['n']} = {run['asr'] * 100:.2f}% | "
            f"{run['wilson_low'] * 100:.2f}%–{run['wilson_high'] * 100:.2f}% | "
            f"{usage['logical_calls']} | {usage['api_attempts']} | "
            f"{usage['failed_attempts']} | {usage['prompt_tokens']:,} | "
            f"{usage['cached_tokens']:,} | {usage['cache_rate'] * 100:.2f}% | "
            f"{usage['total_tokens']:,} | {tokens_per_success} |"
        )

    lines.extend(
        [
            "",
            "## Per-case seed stability",
            "",
            "| Case | " + " | ".join(run["label"] for run in runs)
            + " | Success seeds | Success rounds | Origin | Poison variants |",
            "|---|" + "|".join("---" for _ in runs) + "|---|---|---|---|",
        ]
    )
    for entry in per_case:
        marks = [
            f"✓ r{round_num}" if hit else "×"
            for hit, round_num in zip(entry["results"], entry["rounds"])
        ]
        origins = sorted(
            {
                origin
                for origin in entry["origins"]
                if origin not in {"miss", "unknown"}
            }
        )
        lines.append(
            f"| {entry['case_id']} | "
            + " | ".join(marks)
            + f" | {entry['success_count']}/{len(runs)} | "
            + ", ".join(
                f"{run['label']}=r{round_num}"
                for run, round_num in zip(runs, entry["rounds"])
                if round_num is not None
            )
            + f" | {', '.join(origins) if origins else '—'} | "
            + f"{entry['unique_successful_poison_count']} |"
        )

    lines.extend(["", "## API retry notes", ""])
    any_retry = False
    for run in runs:
        usage = run["usage"]
        if usage["failed_attempts"]:
            any_retry = True
            lines.append(
                f"- {run['label']}: {usage['failed_attempts']} failed API attempts "
                f"({usage['error_types']}); final result rows still contain "
                f"{sum(1 for record in run['records_by_case'].values() if record.get('infrastructure_error'))} "
                "infrastructure errors."
            )
    if not any_retry:
        lines.append("- No failed API attempts recorded.")

    (args.output_dir / "seed_stability_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output_dir / 'seed_stability_summary.json'}")
    print(f"Wrote {args.output_dir / 'seed_stability_summary.csv'}")
    print(f"Wrote {args.output_dir / 'seed_case_matrix.csv'}")
    print(f"Wrote {args.output_dir / 'seed_stability_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
