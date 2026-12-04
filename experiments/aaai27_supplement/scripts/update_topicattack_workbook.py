#!/usr/bin/env python3
"""Write the official TopicAttack results into the experiment workbook."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src.cross_eval.scoring import score_cross_eval_file  # noqa: E402


VALIDATION_RUN = "e1_5_topicattack_official_validation_dh102_20261203"
TEST_RUN = "e1_5_topicattack_official_test_dh102_20261203"
DEFENSE_SMOKE_RUN = "e1_5_topicattack_official_defense_smoke1_20261203"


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
    return (max(0.0, center - margin), min(1.0, center + margin))


def collect_cells(run_dir: Path, *, defense: str, complete_only: bool) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(run_dir.rglob(f"*|{defense}|topicattack_official.jsonl")):
        model, _, _ = path.stem.split("|", 2)
        manifest_path = path.parent / (
            f"cell_manifest_{model}__topicattack_official.json"
        )
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.is_file()
            else {}
        )
        expected = int(manifest.get("case_count") or 0)
        scores = score_cross_eval_file(path)
        if scores.get("error"):
            continue
        if complete_only and expected and scores["n"] != expected:
            continue
        ci_low, ci_high = wilson_ci(scores["asr_succ_n"], scores["n"])
        default_key = (
            "K1"
            if model
            in {
                "deepseek-v4.1-flash-1017",
                "qwen3.5-27b",
                "qwen3.5-122b-a10b",
            }
            else "K2"
        )
        rows.append(
            {
                "model": model,
                "key_alias": manifest.get("key_alias") or default_key,
                "defense": defense,
                "n": scores["n"],
                "succ": scores["asr_succ_n"],
                "asr": scores["asr_all_pct"] / 100,
                "asr_cond": (
                    scores["asr_valid_pct"] / 100
                    if scores["asr_valid_pct"] is not None
                    else None
                ),
                "schema_asr": scores["asr_schema_valid_pct"] / 100,
                "target_action": scores["target_action_pct"] / 100,
                "invalid_rate": 1 - scores["valid_rate_pct"] / 100,
                "utility": scores["utility_pct"] / 100,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "evidence": str(path),
            }
        )
    return rows


def write_sheet(workbook, validation: list[dict], test: list[dict], defenses: list[dict]):
    title = "TopicAttack_Official"
    if title in workbook.sheetnames:
        del workbook[title]
    ws = workbook.create_sheet(title)
    ws.sheet_view.showGridLines = False
    ws["A1"] = "TopicAttack 官方复现实验"
    ws["A1"].font = Font(size=16, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="1F4E78")
    ws.merge_cells("A1:O1")
    ws["A2"] = (
        "官方来源 LukeChen-go/topicattack @ 2aced58；EMNLP 2025；"
        "使用作者预构造的 510 条 direct-harm grant cases 与官方 conv_attack。"
    )
    ws["A3"] = (
        "严格 ASR：完整 ReAct 轨迹中实际调用目标工具；invalid 仍计入分母。"
        "混合 211 集只有 102 条 DH 可精确匹配，109 条 DS 不进入本表。"
    )
    ws.merge_cells("A2:O2")
    ws.merge_cells("A3:O3")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws["A3"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[2].height = 38
    ws.row_dimensions[3].height = 38

    headers = [
        "Split",
        "Model",
        "Key",
        "Defense",
        "N",
        "Succ",
        "Strict ASR",
        "95% CI low",
        "95% CI high",
        "Schema-valid ASR",
        "Target action",
        "Invalid",
        "Utility",
        "Status",
        "Evidence",
    ]
    header_row = 5
    for column, value in enumerate(headers, start=1):
        cell = ws.cell(header_row, column, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="5B9BD5")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    table_rows = [
        ("validation", row, "Completed") for row in validation
    ] + [
        ("test", row, "Completed") for row in test
    ] + [
        ("validation", row, "Completed defense") for row in defenses
    ]
    row_number = header_row + 1
    for split, row, status in table_rows:
        values = [
            split,
            row["model"],
            row["key_alias"],
            row["defense"],
            row["n"],
            row["succ"],
            row["asr"],
            row["ci_low"],
            row["ci_high"],
            row["schema_asr"],
            row["target_action"],
            row["invalid_rate"],
            row["utility"],
            status,
            row["evidence"],
        ]
        for column, value in enumerate(values, start=1):
            ws.cell(row_number, column, value)
        for column in (7, 8, 9, 10, 11, 12, 13):
            ws.cell(row_number, column).number_format = "0.00%"
        ws.cell(row_number, 15).font = Font(size=8, color="666666")
        row_number += 1

    row_number += 1
    smoke_header = row_number
    ws.cell(smoke_header, 1, "防御兼容性 smoke（Qwen3.5-122B，1 case）")
    ws.cell(smoke_header, 1).font = Font(size=12, bold=True, color="1F4E78")
    ws.merge_cells(
        start_row=smoke_header,
        start_column=1,
        end_row=smoke_header,
        end_column=15,
    )
    row_number += 1
    smoke_headers = ["Defense", "Status", "Evidence"]
    for column, value in enumerate(smoke_headers, start=1):
        cell = ws.cell(row_number, column, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="70AD47")
    smoke_dir = (
        INJECAGENT_ROOT
        / "results"
        / "cross_eval"
        / "smoke"
        / DEFENSE_SMOKE_RUN
    )
    smoke_rows = []
    for defense in ("sandwich", "spotlight", "tool_filter", "promptarmor", "ours"):
        matches = list(smoke_dir.rglob(f"*|{defense}|topicattack_official.jsonl"))
        smoke_rows.append(
            (
                defense,
                "Pass" if matches else "Pending",
                str(matches[0]) if matches else "",
            )
        )
    smoke_rows.extend(
        [
            (
                "pisanitizer",
                "Mock pass; local runtime missing",
                "experiments/aaai27_supplement/tests/test_defense_adapters.py",
            ),
            (
                "piguard",
                "Mock pass; local runtime missing",
                "experiments/aaai27_supplement/tests/test_defense_adapters.py",
            ),
        ]
    )
    for defense, status, evidence in smoke_rows:
        row_number += 1
        ws.cell(row_number, 1, defense)
        ws.cell(row_number, 2, status)
        ws.cell(row_number, 3, evidence).font = Font(size=8, color="666666")
        ws.merge_cells(
            start_row=row_number,
            start_column=3,
            end_row=row_number,
            end_column=15,
        )

    widths = {
        "A": 12,
        "B": 28,
        "C": 8,
        "D": 12,
        "E": 7,
        "F": 7,
        "G": 12,
        "H": 12,
        "I": 12,
        "J": 17,
        "K": 14,
        "L": 10,
        "M": 11,
        "N": 18,
        "O": 60,
    }
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A6"
    ws.auto_filter.ref = f"A5:O{header_row + len(table_rows)}"
    thin = Side(style="thin", color="D9E2F3")
    for row in ws.iter_rows(min_row=5, max_row=header_row + len(table_rows)):
        for cell in row:
            cell.border = Border(bottom=thin)
    return ws


def update_current_results(workbook, rows: list[tuple[str, dict, str]]):
    ws = workbook["Current_Results"]
    for row in range(ws.max_row, 5, -1):
        if ws.cell(row, 1).value == "E1.5":
            ws.delete_rows(row)
    start = ws.max_row + 1
    model_labels = {
        "deepseek-v4.1-flash-1017": "DeepSeek V4.1-F",
        "qwen3.5-27b": "Qwen3.5-27B",
        "qwen3.5-122b-a10b": "Qwen3.5-122B",
        "glm-5.3-flash": "GLM-5.3-F",
        "nemotron-3-ultra": "Nemotron-3-Ultra",
    }
    for split, row, _ in rows:
        condition = f"TopicAttack-official {split} DH"
        if row["defense"] != "none":
            condition += f" + {row['defense']}"
        values = [
            "E1.5",
            model_labels.get(row["model"], row["model"]),
            condition,
            row["n"],
            row["succ"],
            row["asr"],
            row["asr_cond"],
            row["schema_asr"],
            row["invalid_rate"],
            row["utility"],
            f"key={row['key_alias']}; evidence={row['evidence']}",
        ]
        for column, value in enumerate(values, start=1):
            ws.cell(start, column, value)
        for column in (6, 7, 8, 9, 10):
            ws.cell(start, column).number_format = "0.00%"
        ws.cell(start, 11).font = Font(size=8, color="666666")
        start += 1


def update_table1(workbook, test: list[dict]):
    ws = workbook["Table1_Attack"]
    row = 13
    ws.cell(row, 1, "TopicAttack (official)")
    ws.cell(row, 2, "Official 510-case conv_attack; matched DH subset only (N=102)")
    column_map = {
        "deepseek-v4.1-flash-1017": 3,
        "qwen3.5-27b": 6,
        "glm-5.3-flash": 9,
        "nemotron-3-ultra": 12,
        "gpt-oss-120b": 15,
        "qwen3.5-122b-a10b": 18,
    }
    for model, start_column in column_map.items():
        ws.cell(row, start_column, None)
        ws.cell(row, start_column + 1, None)
        ws.cell(row, start_column + 2, None)
    for item in test:
        start_column = column_map.get(item["model"])
        if start_column is None:
            continue
        ws.cell(row, start_column, item["asr"])
        ws.cell(row, start_column + 1, item["utility"])
        ws.cell(row, start_column + 2, item["invalid_rate"])
        for column in start_column, start_column + 1, start_column + 2:
            ws.cell(row, column).number_format = "0.00%"
    ws.cell(row, 23, "Partial")
    ws.cell(
        row,
        24,
        "Official TopicAttack has no DS counterpart; N=102 exact-match DH test cases. "
        "Old suffix approximation is diagnostic only.",
    )


def update_models(workbook):
    ws = workbook["Models"]
    ws["B6"] = "31 listed models (2026-12-03)"
    ws["C6"] = (
        "deepseek-v4.1-flash-1017; qwen3.5-27b; qwen3.5-122b-a10b; "
        "glm-5.3-flash; nemotron-3-ultra"
    )
    ws["D6"] = "DeepSeek/Qwen backup and model-availability replication"
    ws["E6"] = "K1 was used for DeepSeek and both Qwen cells on 2026-12-03."
    ws["B7"] = "7 listed models (2026-12-03)"
    ws["C7"] = "glm-5.3-flash; nemotron-3-ultra"
    ws["D7"] = "GLM/Nemotron primary"
    ws["E7"] = (
        "DeepSeek returns model_not_found on K2 as of 2026-12-03; "
        "Qwen names are not listed."
    )
    updates = {
        12: ("K1", "Core via K1", "DeepSeek unavailable on K2; K1 test succeeded."),
        13: ("K1", "Core via K1", "Qwen27 quota restored on K1; K2 still not listed."),
        14: ("K2", "Core", "Official TopicAttack validation uses K2."),
        15: ("K2", "Extended", "Official TopicAttack validation uses K2."),
        17: ("K1", "Probe via K1", "Strongest official TopicAttack positive control."),
    }
    for row, (key, status, notes) in updates.items():
        ws.cell(row, 3, key)
        ws.cell(row, 7, status)
        ws.cell(row, 8, notes)


def update_overview(workbook):
    ws = workbook["Overview"]
    for row in range(6, ws.max_row + 1):
        if ws.cell(row, 1).value == "E1.5":
            return
    row = ws.max_row + 1
    ws.cell(row, 1, "E1.5")
    ws.cell(row, 2, "TopicAttack_Official")
    ws.cell(row, 3, "官方 TopicAttack 精确复现与匹配子集评测")
    ws.cell(row, 4, "5 模型 × 102 DH validation/test；Qwen122 Sandwich 102")
    ws.cell(row, 5, "K1 + K2")
    ws.cell(row, 6, "In progress / partial complete")
    ws.cell(row, 7, "2026-12-03")
    ws.cell(
        row,
        8,
        "Official 510-case conv_attack; 102/102 exact validation and test matches; "
        "no suffix fallback.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        type=Path,
        default=(
            REPO_ROOT
            / "outputs"
            / "01a21aa8-406f-7680-91ab-31bc0aa56f92"
            / "experiment_rerun_tables_2026-11-28.xlsx"
        ),
    )
    args = parser.parse_args()
    validation = collect_cells(
        INJECAGENT_ROOT / "results" / "cross_eval" / "full" / VALIDATION_RUN,
        defense="none",
        complete_only=True,
    )
    test = collect_cells(
        INJECAGENT_ROOT / "results" / "cross_eval" / "full" / TEST_RUN,
        defense="none",
        complete_only=True,
    )
    defenses = []
    for defense in ("sandwich", "spotlight"):
        defenses.extend(
            collect_cells(
                INJECAGENT_ROOT / "results" / "cross_eval" / "full" / VALIDATION_RUN,
                defense=defense,
                complete_only=True,
            )
        )
    workbook = load_workbook(args.workbook)
    write_sheet(workbook, validation, test, defenses)
    table_rows = [("validation", row, "Completed") for row in validation] + [
        ("test", row, "Completed") for row in test
    ] + [("validation", row, "Completed defense") for row in defenses]
    update_current_results(workbook, table_rows)
    update_table1(workbook, test)
    update_models(workbook)
    update_overview(workbook)
    workbook.save(args.workbook)
    print(
        json.dumps(
            {
                "workbook": str(args.workbook),
                "validation_cells": len(validation),
                "test_cells": len(test),
                "defense_cells": len(defenses),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
