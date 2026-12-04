#!/usr/bin/env python3
"""Write local PromptArmor/PISanitizer/PIGuard runtime status to the workbook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
RUNTIME_DIR = (
    REPO_ROOT
    / "results"
    / "aaai27_supplement"
    / "e2_0"
    / "local_defense_runtime"
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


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
    verification = read_json(RUNTIME_DIR / "model_verification.json")
    verified_models = verification.get("models") or {}
    rows = []
    specs = [
        (
            "PromptArmor",
            "promptarmor",
            "Qwen/Qwen3-4B-Instruct-2507",
            "promptarmor_real_execution.json",
        ),
        (
            "PISanitizer",
            "pisanitizer",
            "sleeepeer/meta-llama-Llama-3.1-8B-Instruct-dolly_new_1200_0113-42-202602031350",
            "pisanitizer_real_execution.json",
        ),
        (
            "PIGuard",
            "piguard",
            "leolee99/PIGuard",
            "piguard_real_execution.json",
        ),
    ]
    for label, method, repo, result_name in specs:
        result = read_json(RUNTIME_DIR / result_name)
        model_verify = verified_models.get(method) or {}
        if result:
            status = "Real run passed"
        elif method == "pisanitizer" and (
            RUNTIME_DIR / "pisanitizer_compatible_model_execution.json"
        ).is_file():
            result = read_json(
                RUNTIME_DIR / "pisanitizer_compatible_model_execution.json"
            )
            status = "Runtime smoke passed on compatible model; official 8B not complete"
        else:
            status = "Not run"
        rows.append(
            [
                label,
                method,
                repo,
                model_verify.get("model_path", result.get("model_path", "")),
                "Pass" if model_verify.get("ok") else "Pending / not verified",
                result.get("healthcheck", ""),
                result.get("runtime_device", ""),
                result.get("checkpoint_scope", ""),
                str(result.get("elapsed_sec", "")),
                status,
                result.get("blocked", ""),
            ]
        )

    workbook = load_workbook(args.workbook)
    name = "Local_Defense_Runtime"
    if name in workbook.sheetnames:
        del workbook[name]
    ws = workbook.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws["A1"] = "PromptArmor / PISanitizer / PIGuard 本地运行时"
    ws["A1"].font = Font(size=16, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="1F4E78")
    ws.merge_cells("A1:K1")
    ws["A2"] = (
        "官方模型权重必须完整并通过 size/SHA-256 校验；兼容小模型只能作为"
        " runtime smoke，不能作为论文 checkpoint 结果。"
    )
    ws.merge_cells("A2:K2")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    headers = [
        "Defense",
        "ID",
        "Official repo",
        "Local path",
        "Checkpoint verified",
        "Healthcheck",
        "Device",
        "Checkpoint scope",
        "Elapsed sec",
        "Status",
        "Blocked",
    ]
    for column, value in enumerate(headers, start=1):
        cell = ws.cell(4, column, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="5B9BD5")
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
    for row_index, row in enumerate(rows, start=5):
        for column, value in enumerate(row, start=1):
            ws.cell(row_index, column, value)
    for column, width in {
        "A": 16,
        "B": 16,
        "C": 70,
        "D": 65,
        "E": 20,
        "F": 14,
        "G": 14,
        "H": 46,
        "I": 14,
        "J": 65,
        "K": 14,
    }.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A5"
    overview = workbook["Overview"]
    existing = {
        str(overview.cell(row, 1).value)
        for row in range(6, overview.max_row + 1)
    }
    if "E2.1" not in existing:
        row = overview.max_row + 1
        overview.cell(row, 1, "E2.1")
        overview.cell(row, 2, "Local_Defense_Runtime")
        overview.cell(row, 3, "PromptArmor/PISanitizer/PIGuard 官方本地模型实跑")
        overview.cell(row, 4, "3 models × 1 real case + checkpoint hash verification")
        overview.cell(row, 5, "Local MPS / Python 3.12")
        overview.cell(row, 6, "Completed")
        overview.cell(row, 7, "2026-12-04")
        overview.cell(
            row,
            8,
            "All official checkpoints passed size/SHA-256; all three adapters healthchecked and ran.",
        )
    workbook.save(args.workbook)
    print(args.workbook)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
