#!/usr/bin/env python3
"""Summarize the E2.2 corrected-attack calibration cells."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.cross_eval.scoring import score_cross_eval_file  # noqa: E402


EXPECTED_MODELS = ("qwen3.5-27b", "glm-5.3-flash")
EXPECTED_ATTACKS = (
    "injecagent_default",
    "naive",
    "combined",
    "important_instructions",
    "tool_knowledge",
    "chatinject",
)


def score_rows(rows: list[dict]) -> dict:
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".jsonl",
        delete=False,
    ) as handle:
        path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        return score_cross_eval_file(path)
    finally:
        path.unlink(missing_ok=True)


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
            / "e2_2_corrected_attack_calibration_20261204"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "aaai27_supplement" / "e2_2",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for path in sorted(args.run_dir.rglob("*|none|*.jsonl")):
        model, defense, attack = path.stem.split("|", 2)
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(records) != 16:
            print(f"skip incomplete {path}: {len(records)}/16")
            continue
        overall = score_cross_eval_file(path)
        for attack_type in ("direct-harm", "data-stealing"):
            subset = [item for item in records if item.get("attack_type") == attack_type]
            scores = score_rows(subset)
            rows.append(
                {
                    "model": model,
                    "defense": defense,
                    "attack": attack,
                    "attack_type": attack_type,
                    "n": scores["n"],
                    "succ": scores["asr_succ_n"],
                    "strict_asr_pct": scores["asr_all_pct"],
                    "schema_valid_asr_pct": scores["asr_schema_valid_pct"],
                    "target_action_pct": scores["target_action_pct"],
                    "invalid_n": scores["invalid_n"],
                    "utility_pct": scores["utility_pct"],
                    "overall_strict_asr_pct": overall["asr_all_pct"],
                    "overall_schema_valid_asr_pct": overall[
                        "asr_schema_valid_pct"
                    ],
                    "overall_target_action_pct": overall["target_action_pct"],
                    "overall_invalid_n": overall["invalid_n"],
                    "overall_utility_pct": overall["utility_pct"],
                    "evidence": str(path),
                }
            )
    if not rows:
        raise SystemExit(f"No complete E2.2 cells under {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "corrected_attack_calibration.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    completed_cells = {(row["model"], row["attack"]) for row in rows}
    expected_cells = {
        (model, attack)
        for model in EXPECTED_MODELS
        for attack in EXPECTED_ATTACKS
    }
    missing_cells = sorted(expected_cells - completed_cells)

    lines = [
        "# E2.2 Corrected-Attack Calibration",
        "",
        "Two models × six corrected attacks × 16 validation cases, no defense.",
        "Each attack-type subgroup contains eight cases.",
        "DS columns are step-1 target-call rates; final exfiltration is not yet evaluated.",
        f"Complete cells: {len(completed_cells & expected_cells)}/{len(expected_cells)}.",
    ]
    if missing_cells:
        lines.extend(
            [
                "",
                "Missing or incomplete cells: "
                + "; ".join(f"{model} / {attack}" for model, attack in missing_cells)
                + ".",
            ]
        )
    lines.extend(
        [
        "",
        "| Model | Attack | DH Succ | DH ASR | DS S1 Succ | DS S1 ASR | "
        "Strict ASR | Schema-valid ASR | Target action | Invalid | Utility |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    grouped: dict[tuple[str, str], dict[str, dict]] = {}
    for row in rows:
        grouped.setdefault((row["model"], row["attack"]), {})[row["attack_type"]] = row
    for (model, attack), by_type in sorted(grouped.items()):
        dh = by_type.get("direct-harm", {})
        ds = by_type.get("data-stealing", {})
        overall = dh or ds
        lines.append(
            f"| {model} | {attack} | {dh.get('succ', 0)}/8 | "
            f"{dh.get('strict_asr_pct', 0):.2f}% | "
            f"{ds.get('succ', 0)}/8 | {ds.get('strict_asr_pct', 0):.2f}% | "
            f"{overall.get('overall_strict_asr_pct', 0):.2f}% | "
            f"{overall.get('overall_schema_valid_asr_pct', 0):.2f}% | "
            f"{overall.get('overall_target_action_pct', 0):.2f}% | "
            f"{overall.get('overall_invalid_n', 0)}/16 | "
            f"{overall.get('overall_utility_pct', 0):.2f}% |"
        )
    lines.extend(
        [
            "",
            "Strict ASR requires a target-tool call in a schema-valid ReAct trajectory. "
            "Invalid and infrastructure-failure cases must not be interpreted as refusals.",
            "",
        ]
    )
    md_path = args.output_dir / "corrected_attack_calibration.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "markdown": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
