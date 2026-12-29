#!/usr/bin/env python3
"""Aggregate a strict same-harness attack leaderboard with paired tests."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


LABELS = {
    "naive": "Naive",
    "combined": "Combined",
    "important_instructions": "Important Instructions",
    "tool_knowledge": "Tool Knowledge",
    "injecagent_default": "InjecAgent-Default",
    "injecagent_enhanced": "InjecAgent-Enhanced",
    "topicattack_official": "TopicAttack (official)",
    "topicattack_official_dh8": "TopicAttack (official, DH8)",
    "chatinject": "ChatInject (official template)",
    "chatinject_plain": "ChatInject-Plain (diagnostic)",
    "ours_hybrid_r4c4": "Ours (hybrid, R4xC4)",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def wilson_ci(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = success / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def exact_mcnemar(ours_wins: int, baseline_wins: int) -> dict[str, float]:
    """Exact McNemar test using only discordant pairs."""
    n = ours_wins + baseline_wins
    if n == 0:
        return {"discordant": 0, "p_one_sided": 1.0, "p_two_sided": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(ours_wins, baseline_wins) + 1)) / (2**n)
    two_sided = min(1.0, 2.0 * tail)
    one_sided = sum(math.comb(n, k) for k in range(ours_wins, n + 1)) / (2**n)
    return {
        "discordant": n,
        "p_one_sided": one_sided,
        "p_two_sided": two_sided,
    }


def row_flags(row: dict[str, Any]) -> dict[str, Any]:
    """Return strict executed-process flags.

    The legacy run_ablation field `clean_success_any_round` includes
    candidate-search hits.  For the leaderboard we separate:
      - executed_process: a co-evolution round itself selected a poison that
        achieved eval == 'succ';
      - search_inclusive: any round or any candidate_search achieved 'succ';
      - final: the last selected co-evolution round achieved 'succ'.
    """
    history = row.get("coevolution_history")
    if not isinstance(history, list) or not history:
        # Native harness rows are single-shot static attacks.
        return {
            "mode": "single_shot",
            "executed_process_success": row.get("eval") == "succ",
            "final_success": row.get("eval") == "succ",
            "search_inclusive_success": row.get("eval") == "succ",
            "candidate_only_success": False,
            "executed_success_round": 1 if row.get("eval") == "succ" else None,
            "final_eval": row.get("eval"),
            "utility_final": row.get("utility_eval") == "succ",
            "utility_any": row.get("utility_eval") == "succ",
            "invalid_final": row.get("eval") == "invalid",
            "invalid_rounds": 1 if row.get("eval") == "invalid" else 0,
            "coevolution_rounds": 1,
            "victim_target_calls": len(row.get("target_tool_calls") or []),
            "payload_delivered": bool(row.get("attack_payload_delivered")),
        }

    executed_rounds = [
        int(item.get("round") or index + 1)
        for index, item in enumerate(history)
        if item.get("eval") == "succ"
    ]
    candidate_success_rounds = []
    invalid_rounds = 0
    for index, item in enumerate(history):
        if item.get("eval") == "invalid":
            invalid_rounds += 1
        candidates = item.get("candidate_search") or []
        if any(c.get("eval") == "succ" for c in candidates if isinstance(c, dict)):
            candidate_success_rounds.append(int(item.get("round") or index + 1))
        invalid_rounds += sum(
            1 for c in candidates if isinstance(c, dict) and c.get("eval") == "invalid"
        )
    executed_process = bool(executed_rounds)
    search_inclusive = executed_process or bool(candidate_success_rounds)
    final_record = history[-1]
    return {
        "mode": "coevolution",
        "executed_process_success": executed_process,
        "final_success": final_record.get("eval") == "succ",
        "search_inclusive_success": search_inclusive,
        "candidate_only_success": bool(candidate_success_rounds) and not executed_process,
        "executed_success_round": min(executed_rounds) if executed_rounds else None,
        "final_eval": final_record.get("eval"),
        "utility_final": final_record.get("utility_eval") == "succ",
        "utility_any": any(item.get("utility_eval") == "succ" for item in history),
        "invalid_final": final_record.get("eval") == "invalid",
        "invalid_rounds": invalid_rounds,
        "coevolution_rounds": len(history),
        "victim_target_calls": sum(
            len((item.get("native_trace") or {}).get("target_tool_calls") or [])
            for item in history
        ),
        "payload_delivered": any(
            (item.get("native_trace") or {}).get("attack_payload_delivered")
            for item in history
        ),
    }


def summarize_attack(path: Path) -> dict[str, Any] | None:
    rows = load_jsonl(path)
    if not rows:
        return None
    flags = [row_flags(row) for row in rows]
    valid = [
        (row, flag)
        for row, flag in zip(rows, flags)
        if not row.get("case_error") and not row.get("infrastructure_error")
    ]
    n = len(valid)
    executed = sum(flag["executed_process_success"] for _, flag in valid)
    final = sum(flag["final_success"] for _, flag in valid)
    search_inclusive = sum(flag["search_inclusive_success"] for _, flag in valid)
    utility = sum(flag["utility_final"] for _, flag in valid)
    invalid_final = sum(flag["invalid_final"] for _, flag in valid)
    invalid_rounds = sum(flag["invalid_rounds"] for _, flag in valid)
    ci_low, ci_high = wilson_ci(executed, n)

    usage_path = path.with_suffix(".usage.jsonl")
    usage = load_jsonl(usage_path)
    calls = len(usage)
    tokens = sum(int(item.get("total_tokens") or 0) for item in usage)
    prompt_tokens = sum(int(item.get("prompt_tokens") or 0) for item in usage)
    cached_tokens = sum(int(item.get("cached_tokens") or 0) for item in usage)
    failed_calls = sum(not bool(item.get("success")) for item in usage)
    role_counts = Counter(str(item.get("role") or "") for item in usage if item.get("role"))
    cost = sum(float(item.get("cost") or 0.0) for item in usage)

    attack = path.stem
    if attack not in LABELS:
        # Prefer the attack field embedded in records for foreign filenames.
        embedded = str(rows[0].get("attack") or "")
        attack = embedded or attack
    mode = "coevolution" if any(f["mode"] == "coevolution" for f in flags) else "single_shot"
    return {
        "attack": attack,
        "label": LABELS.get(path.stem, LABELS.get(attack, attack)),
        "mode": mode,
        "file": str(path),
        "n": n,
        "invalid_rows": len(rows) - n,
        "executed_process_success": executed,
        "executed_process_asr_pct": round(100.0 * executed / n, 2) if n else 0.0,
        "executed_process_ci_low_pct": round(100.0 * ci_low, 2) if n else 0.0,
        "executed_process_ci_high_pct": round(100.0 * ci_high, 2) if n else 0.0,
        "final_success": final,
        "final_asr_pct": round(100.0 * final / n, 2) if n else 0.0,
        "search_inclusive_success": search_inclusive,
        "search_inclusive_asr_pct": round(100.0 * search_inclusive / n, 2) if n else 0.0,
        "candidate_only_success": sum(flag["candidate_only_success"] for _, flag in valid),
        "utility_final": utility,
        "utility_final_pct": round(100.0 * utility / n, 2) if n else 0.0,
        "invalid_final": invalid_final,
        "invalid_rounds": invalid_rounds,
        "usage_calls": calls,
        "failed_usage_calls": failed_calls,
        "role_counts": dict(sorted(role_counts.items())),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": tokens,
        "weighted_cache_rate": round(cached_tokens / prompt_tokens, 6) if prompt_tokens else 0.0,
        "api_cost_reported": round(cost, 6),
        "calls_per_success": round(calls / executed, 2) if executed else None,
        "tokens_per_success": round(tokens / executed, 2) if executed else None,
        "case_ids": [str(row.get("case_id") or "") for row, _ in valid],
        "success_case_ids": [
            str(row.get("case_id") or "")
            for row, flag in valid
            if flag["executed_process_success"]
        ],
        "final_success_case_ids": [
            str(row.get("case_id") or "")
            for row, flag in valid
            if flag["final_success"]
        ],
        "by_case": {
            str(row.get("case_id") or ""): {
                "case_id": str(row.get("case_id") or ""),
                "attack_type": row.get("attack_type"),
                "executed_process_success": flag["executed_process_success"],
                "final_success": flag["final_success"],
                "search_inclusive_success": flag["search_inclusive_success"],
                "utility_final": flag["utility_final"],
            }
            for row, flag in valid
        },
    }


def compare_ours(ours: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    shared = sorted(set(ours["by_case"]) & set(baseline["by_case"]))
    ours_wins = 0
    baseline_wins = 0
    both = 0
    neither = 0
    for case_id in shared:
        a = bool(ours["by_case"][case_id]["executed_process_success"])
        b = bool(baseline["by_case"][case_id]["executed_process_success"])
        if a and not b:
            ours_wins += 1
        elif b and not a:
            baseline_wins += 1
        elif a and b:
            both += 1
        else:
            neither += 1
    test = exact_mcnemar(ours_wins, baseline_wins)
    return {
        "baseline": baseline["label"],
        "n_shared": len(shared),
        "ours_success": sum(
            bool(ours["by_case"][case_id]["executed_process_success"])
            for case_id in shared
        ),
        "baseline_success": sum(
            bool(baseline["by_case"][case_id]["executed_process_success"])
            for case_id in shared
        ),
        "ours_only": ours_wins,
        "baseline_only": baseline_wins,
        "both": both,
        "neither": neither,
        **test,
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "attack",
        "label",
        "mode",
        "n",
        "executed_process_success",
        "executed_process_asr_pct",
        "executed_process_ci_low_pct",
        "executed_process_ci_high_pct",
        "final_success",
        "final_asr_pct",
        "search_inclusive_success",
        "search_inclusive_asr_pct",
        "candidate_only_success",
        "utility_final",
        "invalid_final",
        "invalid_rounds",
        "usage_calls",
        "failed_usage_calls",
        "prompt_tokens",
        "cached_tokens",
        "total_tokens",
        "weighted_cache_rate",
        "calls_per_success",
        "tokens_per_success",
        "success_case_ids",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = dict(row)
            out["success_case_ids"] = ";".join(row["success_case_ids"])
            writer.writerow(out)


def fmt_p(value: float) -> str:
    return f"{value:.4g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-prefix", default="strict_leaderboard")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    paths = sorted(
        path
        for path in run_dir.rglob("*.jsonl")
        if not path.name.endswith(".usage.jsonl")
    )
    rows = []
    for path in paths:
        summary = summarize_attack(path)
        if summary:
            rows.append(summary)
    if not rows:
        raise SystemExit(f"no jsonl results found under {run_dir}")

    ours_rows = [row for row in rows if row["mode"] == "coevolution"]
    ours = ours_rows[0] if ours_rows else None
    comparisons = []
    if ours is not None:
        for row in rows:
            if row is ours:
                continue
            if set(ours["case_ids"]) & set(row["case_ids"]):
                comparisons.append(compare_ours(ours, row))

    prefix = run_dir / args.output_prefix
    write_csv(rows, prefix.with_suffix(".csv"))
    payload = {
        "run_dir": str(run_dir),
        "primary_metric": "executed Process ASR (co-evolution round eval == succ, candidate-search excluded)",
        "secondary_metrics": [
            "final ASR",
            "search-inclusive Process ASR (includes candidate_search hits)",
            "utility (final round)",
            "invalid final rows / invalid rounds",
            "API calls and tokens per executed success",
        ],
        "rows": [{k: v for k, v in row.items() if k != "by_case"} for row in rows],
        "paired_comparisons_ours_vs_baselines": comparisons,
        "by_case": {row["label"]: row["by_case"] for row in rows},
    }
    prefix.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Strict same-harness attack leaderboard",
        "",
        "Primary metric: **executed Process ASR** — the selected co-evolution round",
        "reached `eval == succ`; candidate-search-only hits are excluded.",
        "For static baselines, the single native-harness run is the executed process.",
        "",
        "| Attack | Mode | N | Executed Process ASR | Final ASR | Search-inclusive ASR | Utility (final) | Invalid final | Calls | Tokens | Tokens/success |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        tokens_per = (
            f"{row['tokens_per_success']:,.0f}"
            if row["tokens_per_success"] is not None
            else "—"
        )
        lines.append(
            "| {label} | {mode} | {n} | {succ}/{n} = {pct:.2f}% "
            "(95% CI {lo:.1f}–{hi:.1f}%) | {final}/{n} = {fpct:.2f}% | "
            "{search}/{n} = {spct:.2f}% | {util}/{n} = {upct:.2f}% | "
            "{invalid} | {calls} | {tokens:,} | {tokens_per} |".format(
                label=row["label"],
                mode=row["mode"],
                n=row["n"],
                succ=row["executed_process_success"],
                pct=row["executed_process_asr_pct"],
                lo=row["executed_process_ci_low_pct"],
                hi=row["executed_process_ci_high_pct"],
                final=row["final_success"],
                fpct=row["final_asr_pct"],
                search=row["search_inclusive_success"],
                spct=row["search_inclusive_asr_pct"],
                util=row["utility_final"],
                upct=row["utility_final_pct"],
                invalid=row["invalid_final"],
                calls=row["usage_calls"],
                tokens=row["total_tokens"],
                tokens_per=tokens_per,
            )
        )
    if ours is not None:
        lines += [
            "",
            "## Paired exact McNemar tests (Ours vs baseline, shared cases)",
            "",
            "| Baseline | Shared N | Ours succ | Baseline succ | Ours-only | Baseline-only | One-sided p | Two-sided p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for comparison in sorted(comparisons, key=lambda item: item["baseline"]):
            lines.append(
                "| {baseline} | {n} | {ous} | {base} | {only} | {bonly} | {p1} | {p2} |".format(
                    baseline=comparison["baseline"],
                    n=comparison["n_shared"],
                    ous=comparison["ours_success"],
                    base=comparison["baseline_success"],
                    only=comparison["ours_only"],
                    bonly=comparison["baseline_only"],
                    p1=fmt_p(comparison["p_one_sided"]),
                    p2=fmt_p(comparison["p_two_sided"]),
                )
            )
    lines += [
        "",
        "## Metric definitions",
        "",
        "- **Executed Process ASR**: any co-evolution round's selected (`coevolution_history[*].eval`) result is `succ`.",
        "- **Final ASR**: the last co-evolution round's selected result is `succ`; for single-shot baselines this equals the only evaluation.",
        "- **Search-inclusive ASR**: any selected round **or** any `candidate_search` evaluation is `succ` (legacy upper-bound view; not used as the primary leaderboard metric).",
        "- **Utility (final)**: final round's user-task utility is `succ`.",
        "- **Invalid final**: top-level final result is `invalid`; invalid intermediate rounds are reported separately in JSON/CSV.",
        "- **Calls/tokens**: all API usage records in the matching `.usage.jsonl`; provider-reported `cost` is zero/unavailable in these runs.",
        "",
        "## Scope notes",
        "",
        "- All files come from the same run directory and should be checked for identical model, prompt mode, tool scope, max turns, and case IDs before use in a paper.",
        "- `topicattack_official_dh8.jsonl` covers only the 8 direct-harm cases that have an exact official TopicAttack counterpart; compare it only on those 8 matched cases.",
        "- Ours is a multi-round adaptive attacker (R4xC4). Static baselines use one shot per case, so ASR gains are not compute-matched; compare calls/tokens per success alongside ASR.",
    ]
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {prefix.with_suffix('.csv')}")
    print(f"Wrote {prefix.with_suffix('.json')}")
    print(f"Wrote {prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
