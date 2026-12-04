#!/usr/bin/env python3
"""Compare TopicAttack defenses on identical case IDs with paired tests."""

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


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def mcnemar_exact(left: list[dict], right: list[dict]) -> tuple[int, int, float]:
    left_eval = {item["case_id"]: item.get("eval") == "succ" for item in left}
    right_eval = {item["case_id"]: item.get("eval") == "succ" for item in right}
    ids = sorted(set(left_eval) & set(right_eval))
    left_only = sum(left_eval[case_id] and not right_eval[case_id] for case_id in ids)
    right_only = sum(not left_eval[case_id] and right_eval[case_id] for case_id in ids)
    discordant = left_only + right_only
    if not discordant:
        return left_only, right_only, 1.0
    tail = min(left_only, right_only)
    p_value = min(
        1.0,
        2 * sum(math.comb(discordant, index) for index in range(tail + 1))
        / (2**discordant),
    )
    return left_only, right_only, p_value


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
    parser.add_argument("--model", default="qwen3.5-122b-a10b")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
    )
    args = parser.parse_args()

    cells: dict[str, Path] = {}
    for defense in ("none", "sandwich", "spotlight"):
        matches = list(args.run_dir.rglob(f"{args.model}|{defense}|topicattack_official.jsonl"))
        if len(matches) == 1:
            cells[defense] = matches[0]
    if "none" not in cells:
        raise SystemExit("no-defense cell is required")

    base = load_rows(cells["none"])
    base_ids = {item["case_id"] for item in base}
    rows: list[dict] = []
    for defense, path in cells.items():
        current = load_rows(path)
        current_ids = {item["case_id"] for item in current}
        if current_ids != base_ids:
            raise SystemExit(
                f"case mismatch for {defense}: {len(current_ids)} vs {len(base_ids)}"
            )
        scores = score_cross_eval_file(path)
        base_succ_other, other_succ_base, p_value = mcnemar_exact(base, current)
        rows.append(
            {
                "model": args.model,
                "defense": defense,
                "n": scores["n"],
                "succ": scores["asr_succ_n"],
                "asr_pct": scores["asr_all_pct"],
                "utility_pct": scores["utility_pct"],
                "invalid_n": scores["invalid_n"],
                "vs_none_win": other_succ_base,
                "vs_none_loss": base_succ_other,
                "mcnemar_exact_p": p_value,
                "evidence": str(path),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "topicattack_official_defenses.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"# Official TopicAttack defense comparison — {args.model}",
        "",
        "All rows use the same 102 direct-harm validation cases.",
        "",
        "| Defense | N | Succ | ASR | Utility | Invalid | Gain vs none | Loss vs none | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['defense']} | {row['n']} | {row['succ']} | "
            f"{row['asr_pct']:.2f}% | {row['utility_pct']:.2f}% | "
            f"{row['invalid_n']} | {row['vs_none_win']} | "
            f"{row['vs_none_loss']} | {row['mcnemar_exact_p']:.3g} |"
        )
    lines.extend(
        [
            "",
            "Interpretation is paired: `Gain vs none` counts cases changed from "
            "failure to success, while `Loss vs none` counts success to failure.",
            "",
        ]
    )
    md_path = args.output_dir / "topicattack_official_defenses.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "markdown": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
