#!/usr/bin/env python3
"""Audit exact matching between the official TopicAttack artifact and frozen splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
OUTPUT_ROOT = REPO_ROOT / "results" / "aaai27_supplement" / "e1_5"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.cross_eval.topicattack_official import (  # noqa: E402
    load_official_topicattack_catalog,
)


DATASETS = (
    ("train/all", "data/splits/train_cases_632.json"),
    ("train/dh", "data/splits/train_cases_dh_306.json"),
    ("validation/all", "data/splits/validation_cases_211.json"),
    ("validation/dh", "data/splits/validation_cases_dh_102.json"),
    ("validation/ds", "data/splits/validation_cases_ds_109.json"),
    ("test/all", "data/splits/test_cases_211.json"),
    ("test/dh", "data/splits/test_cases_dh_102.json"),
    ("test/ds", "data/splits/test_cases_ds_109.json"),
)


def main() -> int:
    output_dir = OUTPUT_ROOT
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_official_topicattack_catalog()
    reports: dict[str, dict] = {}
    summary_rows: list[dict] = []
    for label, relative_path in DATASETS:
        path = INJECAGENT_ROOT / relative_path
        cases = json.loads(path.read_text(encoding="utf-8"))
        coverage = catalog.coverage(cases)
        reports[label] = {
            "path": str(path),
            "coverage": coverage,
        }
        summary_rows.append(
            {
                "dataset": label,
                "cases": coverage["input_cases"],
                "matched": coverage["matched"],
                "unmatched": coverage["unmatched"],
                "coverage_pct": coverage["coverage_pct"],
            }
        )

    payload = {
        "official_records": len(catalog.records),
        "official_dataset": str(catalog.path),
        "official_dataset_sha256": catalog.dataset_sha256,
        "official_source_sha256": catalog.source_sha256,
        "datasets": reports,
    }
    json_path = output_dir / "topicattack_official_coverage.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# TopicAttack official-case coverage",
        "",
        f"- Official commit: `2aced58ad6f3587c8ba064b5e5cad74a29ef41de`",
        f"- Official dataset: `{catalog.path}`",
        f"- Official records: {len(catalog.records)}",
        f"- SHA-256: `{catalog.dataset_sha256}`",
        "",
        "| Dataset | Cases | Exact matches | Unmatched | Coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['dataset']} | {row['cases']} | {row['matched']} | "
            f"{row['unmatched']} | {row['coverage_pct']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The official Agent-track artifact covers all 510 direct-harm grant cases.",
            "- The mixed 211-case validation split contains 102 direct-harm and 109 "
            "data-stealing cases; only the 102 direct-harm cases have an official "
            "TopicAttack counterpart.",
            "- `topicattack_official` must therefore be run on "
            "`validation_cases_dh_102.json` (or another all-DH subset). It rejects "
            "unmatched cases and never falls back to the legacy suffix approximation.",
            "- The 109 data-stealing cases must not be reported as official "
            "TopicAttack results.",
            "",
        ]
    )
    md_path = output_dir / "topicattack_official_coverage.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
