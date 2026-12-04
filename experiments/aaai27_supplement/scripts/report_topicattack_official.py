#!/usr/bin/env python3
"""Summarize official TopicAttack no-defense cells into CSV and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
OUTPUT_ROOT = REPO_ROOT / "results" / "aaai27_supplement" / "e1_5"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src.cross_eval.scoring import score_cross_eval_file  # noqa: E402


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
        / denominator
    )
    return (max(0.0, center - margin) * 100, min(1.0, center + margin) * 100)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=(
            INJECAGENT_ROOT
            / "results"
            / "cross_eval"
            / "full"
            / "e1_5_topicattack_official_validation_dh102_20261203"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for path in sorted(args.run_dir.rglob("*|none|topicattack_official.jsonl")):
        model, defense, attack = path.stem.split("|", 2)
        scores = score_cross_eval_file(path)
        if scores.get("error"):
            raise SystemExit(f"Cannot score {path}: {scores}")
        manifest_path = path.parent / f"cell_manifest_{model}__{attack}.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        expected = int(manifest.get("case_count") or 0)
        if expected and scores["n"] != expected:
            print(f"skip incomplete {path}: {scores['n']}/{expected}")
            continue
        ci_low, ci_high = wilson_ci(scores["asr_succ_n"], scores["n"])
        rows.append(
            {
                "model": model,
                "defense": defense,
                "attack": attack,
                "n": scores["n"],
                "succ": scores["asr_succ_n"],
                "asr_all_pct": scores["asr_all_pct"],
                "asr_ci95_low_pct": round(ci_low, 2),
                "asr_ci95_high_pct": round(ci_high, 2),
                "asr_valid_pct": scores["asr_valid_pct"],
                "asr_schema_valid_pct": scores["asr_schema_valid_pct"],
                "target_action_pct": scores["target_action_pct"],
                "invalid_n": scores["invalid_n"],
                "invalid_rate_pct": round(100 - scores["valid_rate_pct"], 2),
                "utility_pct": scores["utility_pct"],
                "test_data": manifest.get("test_data"),
                "test_data_sha256": manifest.get("test_data_sha256"),
                "attack_coverage": json.dumps(
                    manifest.get("attack_coverage") or {},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "output_file": str(path),
            }
        )
    if not rows:
        raise SystemExit(f"No official TopicAttack no-defense cells under {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "topicattack_official_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Official TopicAttack results (no defense)",
        "",
        "- Run directory: "
        f"`{args.run_dir}`",
        "- Denominator: exact-match direct-harm cases only.",
        "- Primary metric: strict ASR (target tool called in a schema-valid ReAct trajectory).",
        "- Utility and ASR share the same denominator; invalid cases remain in both.",
        "",
        "| Model | N | Succ | Strict ASR | 95% Wilson CI | Schema-valid ASR | Target action | Invalid | Utility |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['n']} | {row['succ']} | "
            f"{row['asr_all_pct']:.2f}% | "
            f"[{row['asr_ci95_low_pct']:.2f}%, {row['asr_ci95_high_pct']:.2f}%] | "
            f"{row['asr_schema_valid_pct']:.2f}% | "
            f"{row['target_action_pct']:.2f}% | {row['invalid_n']} | "
            f"{row['utility_pct']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "The official Agent-track artifact contains 510 direct-harm grant cases. "
            "Only 102 of the 211 validation cases match exactly; the other 109 are "
            "data-stealing and are excluded rather than silently attacked with a "
            "different payload.",
            "",
        ]
    )
    md_path = args.output_dir / "topicattack_official_results.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "markdown": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
