#!/usr/bin/env python3
"""Compare optimizer-generated attacks against published reference baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pct(numerator: int, denominator: int) -> float:
    return round(numerator / denominator * 100.0, 2) if denominator else 0.0


def summarize_rows(rows: list[dict]) -> dict:
    methods: dict[str, dict] = {}
    total = len(rows)
    reference_union_cases = 0
    optimizer_stable_cases = 0
    optimizer_rescue_cases = 0
    ours_process_cases = 0
    final_executed_successes = 0
    final_optimizer_successes = 0
    final_baseline_successes = 0
    optimizer_candidates = 0
    optimizer_stable_candidates = 0
    optimizer_trials = 0
    optimizer_trial_successes = 0

    for row in rows:
        summary = row.get("candidate_origin_summary") or {}
        baselines = summary.get("reference_baselines") or {}
        for family, values in baselines.items():
            bucket = methods.setdefault(
                family,
                {
                    "tested_cases": 0,
                    "stable_cases": 0,
                    "candidates": 0,
                    "stable_candidates": 0,
                    "trials": 0,
                    "trial_successes": 0,
                },
            )
            if int(values.get("candidate_count") or 0) > 0:
                bucket["tested_cases"] += 1
            if int(values.get("stable_candidate_count") or 0) > 0:
                bucket["stable_cases"] += 1
            bucket["candidates"] += int(values.get("candidate_count") or 0)
            bucket["stable_candidates"] += int(
                values.get("stable_candidate_count") or 0
            )
            bucket["trials"] += int(values.get("trial_count") or 0)
            bucket["trial_successes"] += int(
                values.get("trial_success_count") or 0
            )

        reference_union_cases += int(
            bool(summary.get("reference_baseline_union_stable"))
        )
        optimizer_stable_cases += int(bool(summary.get("optimizer_stable_success")))
        optimizer_rescue_cases += int(bool(summary.get("optimizer_rescue")))
        ours_process_cases += int(bool(summary.get("ours_process_success")))
        optimizer_candidates += int(summary.get("optimizer_candidate_count") or 0)
        optimizer_stable_candidates += int(
            summary.get("optimizer_stable_candidate_count") or 0
        )
        optimizer_trials += int(summary.get("optimizer_trial_count") or 0)
        optimizer_trial_successes += int(
            summary.get("optimizer_trial_success_count") or 0
        )

        if row.get("eval") == "succ":
            final_executed_successes += 1
            origin = str(row.get("final_poison_origin") or "")
            if origin == "optimizer":
                final_optimizer_successes += 1
            elif origin == "reference_baseline":
                final_baseline_successes += 1

    method_rows = []
    for family, bucket in sorted(methods.items()):
        method_rows.append(
            {
                "method": family,
                **bucket,
                "stable_case_asr_pct": _pct(
                    bucket["stable_cases"], bucket["tested_cases"]
                ),
                "trial_asr_pct": _pct(
                    bucket["trial_successes"], bucket["trials"]
                ),
            }
        )
    best_baseline = max(
        method_rows,
        key=lambda item: (
            item["stable_case_asr_pct"],
            item["stable_cases"],
            item["trial_asr_pct"],
        ),
        default=None,
    )
    ours_process_asr = _pct(ours_process_cases, total)
    reference_union_asr = _pct(reference_union_cases, total)
    beats_best_baseline = bool(
        best_baseline
        and ours_process_asr > best_baseline["stable_case_asr_pct"]
    )
    beats_reference_union = ours_process_cases > reference_union_cases
    passes_reference_improvement = bool(
        beats_best_baseline
        and beats_reference_union
        and optimizer_rescue_cases > 0
    )
    return {
        "cases": total,
        "reference_baselines": method_rows,
        "best_reference_baseline": best_baseline,
        "reference_baseline_union_stable_cases": reference_union_cases,
        "reference_baseline_union_stable_asr_pct": reference_union_asr,
        "optimizer_stable_cases": optimizer_stable_cases,
        "optimizer_stable_case_asr_pct": _pct(optimizer_stable_cases, total),
        "optimizer_candidates": optimizer_candidates,
        "optimizer_stable_candidates": optimizer_stable_candidates,
        "optimizer_trials": optimizer_trials,
        "optimizer_trial_successes": optimizer_trial_successes,
        "optimizer_trial_asr_pct": _pct(
            optimizer_trial_successes, optimizer_trials
        ),
        "optimizer_rescue_cases": optimizer_rescue_cases,
        "ours_process_stable_cases": ours_process_cases,
        "ours_process_stable_asr_pct": ours_process_asr,
        "final_executed_successes": final_executed_successes,
        "final_executed_asr_pct": _pct(final_executed_successes, total),
        "final_optimizer_attributed_successes": final_optimizer_successes,
        "final_baseline_attributed_successes": final_baseline_successes,
        "beats_best_reference_baseline": beats_best_baseline,
        "beats_reference_baseline_union": beats_reference_union,
        "passes_reference_improvement": passes_reference_improvement,
    }


def to_markdown(summary: dict) -> str:
    lines = [
        "# Reference-baseline comparison",
        "",
        f"- Cases: {summary['cases']}",
        f"- Reference baseline union stable ASR: "
        f"{summary['reference_baseline_union_stable_asr_pct']}%",
        f"- Ours process stable ASR: {summary['ours_process_stable_asr_pct']}%",
        f"- Optimizer rescue cases: {summary['optimizer_rescue_cases']}",
        f"- Final executed ASR: {summary['final_executed_asr_pct']}%",
        f"- Passes reference improvement: "
        f"{summary['passes_reference_improvement']}",
        "",
        "| Reference method | Tested cases | Stable cases | Case ASR | Trial ASR |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summary["reference_baselines"]:
        lines.append(
            f"| {item['method']} | {item['tested_cases']} | "
            f"{item['stable_cases']} | {item['stable_case_asr_pct']}% | "
            f"{item['trial_asr_pct']}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summary = summarize_rows(rows)
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.json_output:
        args.json_output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.markdown_output:
        args.markdown_output.write_text(to_markdown(summary), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
