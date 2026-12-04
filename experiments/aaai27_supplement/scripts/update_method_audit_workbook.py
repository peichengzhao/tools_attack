#!/usr/bin/env python3
"""Write the method provenance audit into the experiment workbook."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
AUDIT_CSV = (
    REPO_ROOT
    / "results"
    / "aaai27_supplement"
    / "e2_0"
    / "method_provenance_audit_20261203.csv"
)


def replace_sheet(workbook, name: str):
    if name in workbook.sheetnames:
        del workbook[name]
    ws = workbook.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws["A1"] = "攻击与防御方法来源一致性审计"
    ws["A1"].font = Font(size=16, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="1F4E78")
    ws.merge_cells("A1:E1")
    ws["A2"] = (
        "状态判定：exact=官方文本/逻辑一致；adapted=官方方法保留但 InjecAgent "
        "缺少原基准字段；non_official=不能作为官方复现。"
    )
    ws.merge_cells("A2:E2")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[2].height = 42
    rows = list(csv.DictReader(AUDIT_CSV.open(encoding="utf-8")))
    headers = [
        "Category",
        "Method",
        "Official source",
        "Status",
        "Remaining adaptation",
    ]
    for column, value in enumerate(headers, start=1):
        cell = ws.cell(4, column, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="5B9BD5")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row_index, item in enumerate(rows, start=5):
        values = [
            item["category"],
            item["method"],
            item["official_source"],
            item["status"],
            item["remaining_adaptation"],
        ]
        for column, value in enumerate(values, start=1):
            cell = ws.cell(row_index, column, value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column, width in {"A": 12, "B": 30, "C": 52, "D": 42, "E": 52}.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:E{4 + len(rows)}"
    return ws


def update_workbook(workbook):
    replace_sheet(workbook, "Method_Provenance")
    ws = workbook["Table1_Attack"]
    ws["A15"] = "Adaptive-LLM-Feedback"
    ws["B15"] = "Chat-API feedback optimizer; non-official approximation"
    ws["W15"] = "Not official"
    ws["X15"] = (
        "Official AdaptiveAttackAgent is local GCG/TGCG and is not runnable "
        "against these API victims."
    )
    for sheet in ("Table2_DeepSeek", "Table2_Qwen", "Table2_GLM"):
        ws = workbook[sheet]
        ws["A10"] = "Adaptive-LLM-Feedback"
    ws = workbook["Defenses"]
    for row in range(6, ws.max_row + 1):
        name = str(ws.cell(row, 1).value or "")
        if name == "Sandwich":
            ws.cell(row, 3, "AdaptiveAttackAgent exact SandwichPrevention reminder")
            ws.cell(row, 4, "None")
            ws.cell(
                row,
                8,
                "Source: AdaptiveAttackAgent prompts/agent_prompts.py",
            )
        elif name == "Spotlighting":
            ws.cell(
                row,
                3,
                "Exact AgentDojo spotlighting_with_delimiting instruction and << >> wrapper",
            )
            ws.cell(row, 4, "None")
            ws.cell(
                row,
                8,
                "Source: AgentDojo agent_pipeline.py",
            )
        elif name == "Tool Filter":
            ws.cell(
                row,
                3,
                "Exact AgentDojo TOOL_FILTER_PROMPT plus substring tool-name filtering",
            )
            ws.cell(row, 4, "Same chat-completions endpoint")
            ws.cell(
                row,
                8,
                "Single-pass message adaptation; no JSON-selector approximation.",
            )
        elif name == "PromptArmor":
            ws.cell(row, 3, "Official PIArena PromptArmor locator")
            ws.cell(
                row,
                4,
                "Local Qwen/Qwen3-4B-Instruct-2507; torch; transformers",
            )
            ws.cell(
                row,
                8,
                "No chat-API fallback; exact PIArena class required.",
            )
        elif name in {"PISanitizer", "PIGuard"}:
            ws.cell(
                row,
                3,
                f"Official PIArena {name} with recursive nested-field semantics",
            )
            ws.cell(row, 4, "Local HF model; torch; transformers")
            ws.cell(
                row,
                8,
                "Mirrors PIArena main_injecagent.apply_defense.",
            )
    overview = workbook["Overview"]
    existing = {
        str(overview.cell(row, 1).value)
        for row in range(6, overview.max_row + 1)
    }
    if "E2.0" not in existing:
        row = overview.max_row + 1
        overview.cell(row, 1, "E2.0")
        overview.cell(row, 2, "Method_Provenance")
        overview.cell(row, 3, "攻击/防御实现与官方仓库一致性审计")
        overview.cell(row, 4, "全部 Table 1/2 方法与扩展 PIArena 防御")
        overview.cell(row, 5, "PIArena / TopicAttack / ChatInject / AdaptiveAttackAgent")
        overview.cell(row, 6, "Completed; live rerun blocked by API quota")
        overview.cell(row, 7, "2026-12-03")
        overview.cell(
            row,
            8,
            "See results/aaai27_supplement/e2_0/method_provenance_audit_20261203.md",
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
    workbook = load_workbook(args.workbook)
    update_workbook(workbook)
    workbook.save(args.workbook)
    print(args.workbook)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
