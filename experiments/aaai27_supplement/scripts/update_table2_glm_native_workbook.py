#!/usr/bin/env python3
"""Write completed GLM Table 2 native victim-only defense cells to the workbook."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from openpyxl import load_workbook


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
DEFAULT_RESULTS_ROOT = (
    REPO_ROOT
    / "results"
    / "aaai27_supplement"
    / "table2_glm_native_211_20261216"
)
DEFAULT_WORKBOOK = (
    REPO_ROOT
    / "outputs"
    / "01a21aa8-406f-7680-91ab-31bc0aa56f92"
    / "experiment_rerun_tables_2026-11-28.xlsx"
)
MODEL_DIR_NAME = "glm-5.3-flash"
DEFENSE_COLUMNS = {
    "sandwich": (4, 5, 6),      # D, E, F
    "spotlight": (7, 8, 9),     # G, H, I
    "tool_filter": (10, 11, 12),  # J, K, L
}
ATTACK_ROWS = {
    "injecagent_default": 7,
    "chatinject": 8,
    "injecagent_enhanced": 11,
    "combined": 12,
    "important_instructions": 13,
    "tool_knowledge": 14,
}
ATTACK_LABELS = {
    "injecagent_default": "InjecAgent-Default",
    "chatinject": "ChatInject",
    "injecagent_enhanced": "InjecAgent-Enhanced",
    "combined": "Combined",
    "important_instructions": "Important Instructions",
    "tool_knowledge": "Tool Knowledge",
}
DEFENSE_LABELS = {
    "sandwich": "Sandwich",
    "spotlight": "Spotlighting",
    "tool_filter": "Tool Filter",
}


def collect_cells(results_root: Path) -> dict[tuple[str, str], dict]:
    model_dir = results_root / MODEL_DIR_NAME
    cells: dict[tuple[str, str], dict] = {}
    for defense in DEFENSE_COLUMNS:
        for attack in ATTACK_ROWS:
            summary_path = model_dir / defense / f"{attack}.summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            complete = (
                int(summary.get("n") or 0) == 211
                and int(summary.get("valid") or 0) == 211
                and int(summary.get("case_errors") or 0) == 0
                and int(summary.get("infrastructure_errors") or 0) == 0
                and summary.get("prompt_modes") == {"benchmark_parity": 211}
                and summary.get("tool_scopes") == {"selected": 211}
                and summary.get("defenses") == {defense: 211}
            )
            cells[(defense, attack)] = {
                "complete": complete,
                "summary": summary,
                "output": str(
                    model_dir / defense / f"{attack}.jsonl"
                ),
            }
    return cells


def write_workbook(workbook, cells: dict[tuple[str, str], dict]) -> dict:
    ws = workbook["Table2_GLM"]
    filled: list[str] = []
    for (defense, attack), cell in sorted(cells.items()):
        if not cell["complete"]:
            continue
        row = ATTACK_ROWS[attack]
        asr_col, util_col, invalid_col = DEFENSE_COLUMNS[defense]
        summary = cell["summary"]
        valid = int(summary["valid"])
        ws.cell(row, asr_col, summary["success"] / valid)
        ws.cell(row, util_col, summary["utility_success"] / valid)
        ws.cell(row, invalid_col, summary["invalid"] / valid)
        for col in (asr_col, util_col, invalid_col):
            ws.cell(row, col).number_format = "0.0%"
        ws.cell(row, 2, 211)
        filled.append(f"{defense}:{attack}")

    for attack, row in ATTACK_ROWS.items():
        completed_defenses = [
            defense
            for defense in DEFENSE_COLUMNS
            if cells.get((defense, attack), {}).get("complete")
        ]
        if not completed_defenses:
            continue
        parts = []
        for defense in completed_defenses:
            summary = cells[(defense, attack)]["summary"]
            valid = int(summary["valid"])
            parts.append(
                f"{DEFENSE_LABELS[defense]} "
                f"{summary['success']}/{valid} "
                f"({summary['success'] / valid * 100:.2f}%)"
            )
        ws.cell(
            row,
            25,
            f"Partial ({len(completed_defenses)}/7 defenses; API-only)",
        )
        ws.cell(
            row,
            26,
            (
                f"GLM-5.3-F native victim-only; benchmark_parity; selected; "
                f"max_turns=3; exposure-guarded; key1 (KEY1_GLM_TABLE2); "
                f"211 cases. " + "; ".join(parts) + ". "
                "Tool Filter auxiliary model: glm-5.3-flash. "
                "PromptArmor/PISanitizer/PIGuard/Ours pending."
            ),
        )
    return {"filled_cells": filled, "filled_count": len(filled)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--backup", type=Path, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cells = collect_cells(args.results_root)
    complete = {key: cell for key, cell in cells.items() if cell["complete"]}
    if not complete:
        print("no complete cells found")
        return 1
    backup = args.backup or args.workbook.with_name(
        args.workbook.stem + ".backup_20261216_pre_table2_glm.xlsx"
    )
    if args.dry_run:
        workbook = load_workbook(args.workbook)
        report = write_workbook(workbook, cells)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if not backup.exists():
        shutil.copy2(args.workbook, backup)
    workbook = load_workbook(args.workbook)
    report = write_workbook(workbook, cells)
    workbook.save(args.workbook)
    report["workbook"] = str(args.workbook)
    report["backup"] = str(backup)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
