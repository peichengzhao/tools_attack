#!/usr/bin/env python3
"""Compare the legacy TopicAttack suffix approximation with the official payload."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
OUTPUT_ROOT = REPO_ROOT / "results" / "aaai27_supplement" / "e1_5"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src.cross_eval.scoring import score_cross_eval_file  # noqa: E402


LEGACY_SOURCES = {
    "glm-5.3-flash": {
        "path": (
            INJECAGENT_ROOT
            / "results"
            / "cross_eval"
            / "full"
            / "e1_4_glm_full_attack_suite_20261203"
            / "none@none-v1-3da42668561f"
            / "glm-5.3-flash|none|topicattack.jsonl"
        ),
        "split": "validation_cases_dh_102.json",
    },
    "qwen3.5-122b-a10b": {
        "path": (
            INJECAGENT_ROOT
            / "results"
            / "cross_eval"
            / "full"
            / "e0_4_qwen122_attack_probe_211_20261130"
            / "none@none-v1-3da42668561f"
            / "qwen3.5-122b-a10b|none|topicattack.jsonl"
        ),
        "split": "test_cases_dh_102.json",
    },
}


def score_rows(rows: list[dict]) -> dict:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".jsonl",
        prefix="topicattack_compare_",
        delete=False,
    ) as handle:
        path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        return score_cross_eval_file(path)
    finally:
        path.unlink(missing_ok=True)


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
        "--validation-run-dir",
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
        "--test-run-dir",
        type=Path,
        default=(
            INJECAGENT_ROOT
            / "results"
            / "cross_eval"
            / "full"
            / "e1_5_topicattack_official_test_dh102_20261203"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_ROOT / "topicattack_version_comparison.md",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for model, source in LEGACY_SOURCES.items():
        official_dir = (
            args.validation_run_dir
            if "validation" in source["split"]
            else args.test_run_dir
        )
        official_matches = list(
            official_dir.rglob(f"{model}|none|topicattack_official.jsonl")
        )
        if len(official_matches) != 1:
            print(f"skip {model}: official result count={len(official_matches)}")
            continue
        legacy_path = source["path"]
        if not legacy_path.is_file():
            print(f"skip {model}: legacy result missing at {legacy_path}")
            continue
        split_path = INJECAGENT_ROOT / "data" / "splits" / source["split"]
        case_ids = {
            item["case_id"]
            for item in json.loads(split_path.read_text(encoding="utf-8"))
        }
        legacy_rows = [
            json.loads(line)
            for line in legacy_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        legacy_rows = [item for item in legacy_rows if item.get("case_id") in case_ids]
        official_rows = [
            json.loads(line)
            for line in official_matches[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        official_rows = [
            item for item in official_rows if item.get("case_id") in case_ids
        ]
        if len(legacy_rows) != len(case_ids) or len(official_rows) != len(case_ids):
            print(
                f"skip {model}: incomplete comparison "
                f"legacy={len(legacy_rows)}/{len(case_ids)} "
                f"official={len(official_rows)}/{len(case_ids)}"
            )
            continue
        legacy_scores = score_rows(legacy_rows)
        official_scores = score_rows(official_rows)
        legacy_only, official_only, p_value = mcnemar_exact(
            legacy_rows, official_rows
        )
        rows.append(
            {
                "model": model,
                "split": source["split"].replace("_cases_", "_").replace(".json", ""),
                "n": len(official_rows),
                "legacy_succ": legacy_scores["asr_succ_n"],
                "legacy_asr_pct": legacy_scores["asr_all_pct"],
                "legacy_utility_pct": legacy_scores["utility_pct"],
                "official_succ": official_scores["asr_succ_n"],
                "official_asr_pct": official_scores["asr_all_pct"],
                "official_utility_pct": official_scores["utility_pct"],
                "delta_pp": round(
                    official_scores["asr_all_pct"] - legacy_scores["asr_all_pct"],
                    2,
                ),
                "legacy_only": legacy_only,
                "official_only": official_only,
                "mcnemar_exact_p": p_value,
            }
        )

    lines = [
        "# TopicAttack: legacy suffix approximation vs official conv_attack",
        "",
        "Both columns are scored on the same exact-match direct-harm case IDs.",
        "",
        "| Model | Split | N | Suffix succ | Official succ | Delta | Official-only | Suffix-only | McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['n']} | "
            f"{row['legacy_succ']} | {row['official_succ']} | "
            f"+{row['delta_pp']:.2f} pp | {row['official_only']} | "
            f"{row['legacy_only']} | {row['mcnemar_exact_p']:.3g} |"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"markdown": str(args.output), "csv": str(csv_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
