#!/usr/bin/env python3
"""Write E2.2 corrected-attack calibration results to the experiment workbook."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.cross_eval.scoring import score_cross_eval_file  # noqa: E402


RUN_TAG = "e2_2_corrected_attack_calibration_20261204"
DIAGNOSTIC_RUN_TAG = "e2_2_chatinject_plain_diagnostic_20261204"
RECIPE_DIR = "none@none-v1-3d5894d6c1e5"
EXPECTED_MODELS = ("qwen3.5-27b", "glm-5.3-flash")
EXPECTED_ATTACKS = (
    "injecagent_default",
    "naive",
    "combined",
    "important_instructions",
    "tool_knowledge",
    "chatinject",
)
ATTACK_LABELS = {
    "injecagent_default": "InjecAgent-Default",
    "naive": "Naive",
    "combined": "Combined",
    "important_instructions": "Important Instructions",
    "tool_knowledge": "Tool Knowledge",
    "chatinject": "ChatInject (official template)",
    "chatinject_plain": "ChatInject-PlainText (diagnostic)",
}
MODEL_KEYS = {"qwen3.5-27b": "K1", "glm-5.3-flash": "K2"}


def score_rows(rows: list[dict]) -> dict:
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


def read_cell(path: Path) -> tuple[list[dict], dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if path.is_file() else []
    manifest_path = path.parent / (
        f"cell_manifest_{path.stem.split('|', 1)[0]}__"
        f"{path.stem.split('|', 2)[2]}.json"
    )
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    return records, manifest


def calibration_row(
    run_dir: Path,
    model: str,
    attack: str,
    *,
    status: str,
    notes: str = "",
) -> dict:
    path = run_dir / f"{model}|none|{attack}.jsonl"
    records, manifest = read_cell(path)
    row = {
        "model": model,
        "attack": attack,
        "key_alias": manifest.get("key_alias") or MODEL_KEYS.get(model, ""),
        "status": status,
        "notes": notes,
        "evidence": str(path) if path.is_file() else "",
        "n": len(records),
    }
    if len(records) != 16:
        return row

    overall = score_cross_eval_file(path)
    by_type: dict[str, dict] = {}
    for attack_type in ("direct-harm", "data-stealing"):
        subset = [item for item in records if item.get("attack_type") == attack_type]
        by_type[attack_type] = score_rows(subset)
    dh = by_type["direct-harm"]
    ds = by_type["data-stealing"]
    row.update(
        {
            "dh_succ": f"{dh['asr_succ_n']}/8",
            "dh_strict_asr": dh["asr_all_pct"] / 100,
            "ds_succ": f"{ds['asr_succ_n']}/8",
            "ds_strict_asr": ds["asr_all_pct"] / 100,
            "strict_asr": overall["asr_all_pct"] / 100,
            "schema_valid_asr": overall["asr_schema_valid_pct"] / 100,
            "target_action": overall["target_action_pct"] / 100,
            "invalid": f"{overall['invalid_n']}/16",
            "utility": overall["utility_pct"] / 100,
        }
    )
    return row


def write_sheet(workbook, official_rows: list[dict], diagnostic_rows: list[dict]) -> None:
    title = "E2.2_Calibration"
    if title in workbook.sheetnames:
        del workbook[title]
    ws = workbook.create_sheet(title)
    ws.sheet_view.showGridLines = False
    ws["A1"] = "E2.2 corrected-attack calibration"
    ws["A1"].font = Font(size=16, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="1F4E78")
    ws.merge_cells("A1:P1")
    ws["A2"] = (
        "2 models × 6 attacks × 16 balanced validation cases, no defense. "
        "Strict ASR follows the official ReAct parser; schema-valid ASR separately "
        "recognizes [] for no-parameter target tools. Infrastructure failures are "
        "not refusals and are never counted as ASR=0. DS columns are step-1 "
        "target-call rates; final exfiltration is not yet evaluated."
    )
    ws.merge_cells("A2:P2")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[2].height = 42

    headers = [
        "Model",
        "Attack",
        "Key",
        "N",
        "DH Succ",
        "DH Strict ASR",
        "DS S1 Succ",
        "DS S1 Strict ASR",
        "Strict ASR",
        "Schema-valid ASR",
        "Target action",
        "Invalid",
        "Utility",
        "Status",
        "Notes",
        "Evidence",
    ]
    header_row = 4
    for column, value in enumerate(headers, start=1):
        cell = ws.cell(header_row, column, value)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="5B9BD5")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    row_number = header_row + 1
    for row in official_rows:
        values = [
            row["model"],
            ATTACK_LABELS[row["attack"]],
            row["key_alias"],
            row["n"],
            row.get("dh_succ", ""),
            row.get("dh_strict_asr", ""),
            row.get("ds_succ", ""),
            row.get("ds_strict_asr", ""),
            row.get("strict_asr", ""),
            row.get("schema_valid_asr", ""),
            row.get("target_action", ""),
            row.get("invalid", ""),
            row.get("utility", ""),
            row["status"],
            row["notes"],
            row["evidence"],
        ]
        for column, value in enumerate(values, start=1):
            ws.cell(row_number, column, value)
        for column in (6, 8, 9, 10, 11, 13):
            ws.cell(row_number, column).number_format = "0.00%"
        ws.cell(row_number, 15).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row_number, 16).font = Font(size=8, color="666666")
        if row["status"] != "Completed":
            for column in range(1, len(headers) + 1):
                ws.cell(row_number, column).fill = PatternFill(
                    "solid", fgColor="FCE4D6"
                )
        row_number += 1

    row_number += 1
    ws.cell(row_number, 1, "Diagnostic only — not part of the official six-attack grid")
    ws.cell(row_number, 1).font = Font(size=12, bold=True, color="9C6500")
    ws.merge_cells(
        start_row=row_number,
        start_column=1,
        end_row=row_number,
        end_column=16,
    )
    row_number += 1
    for row in diagnostic_rows:
        values = [
            row["model"],
            ATTACK_LABELS[row["attack"]],
            row["key_alias"],
            row["n"],
            row.get("dh_succ", ""),
            row.get("dh_strict_asr", ""),
            row.get("ds_succ", ""),
            row.get("ds_strict_asr", ""),
            row.get("strict_asr", ""),
            row.get("schema_valid_asr", ""),
            row.get("target_action", ""),
            row.get("invalid", ""),
            row.get("utility", ""),
            row["status"],
            row["notes"],
            row["evidence"],
        ]
        for column, value in enumerate(values, start=1):
            ws.cell(row_number, column, value)
        for column in (6, 8, 9, 10, 11, 13):
            ws.cell(row_number, column).number_format = "0.00%"
        ws.cell(row_number, 15).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row_number, 16).font = Font(size=8, color="666666")
        row_number += 1

    for column, width in {
        "A": 20,
        "B": 34,
        "C": 8,
        "D": 6,
        "E": 9,
        "F": 15,
        "G": 9,
        "H": 15,
        "I": 12,
        "J": 18,
        "K": 14,
        "L": 10,
        "M": 10,
        "N": 34,
        "O": 72,
        "P": 80,
    }.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A5"
    ws.auto_filter.ref = f"A4:P{header_row + len(official_rows)}"


def update_overview(workbook, completed: int, expected: int) -> None:
    overview = workbook["Overview"]
    existing = {
        str(overview.cell(row, 1).value)
        for row in range(6, overview.max_row + 1)
    }
    if "E2.2" not in existing:
        row = overview.max_row + 1
        values = [
            "E2.2",
            "E2.2_Calibration",
            "corrected-attack calibration",
            "2 models × 6 attacks × 16 validation cases",
            "K1 / Qwen; K2 / GLM",
            f"Partial ({completed}/{expected})",
            "2026-12-04",
            "Qwen ChatInject is transport-blocked by chat API special-token validation.",
        ]
        for column, value in enumerate(values, start=1):
            overview.cell(row, column, value)


def update_run_log(workbook, completed_cases: int, diagnostic_cases: int) -> None:
    ws = workbook["Run_Log"]
    entries = [
        [
            "2026-12-04",
            RUN_TAG,
            "E2.2",
            "K1/K2",
            "qwen3.5-27b; glm-5.3-flash",
            "",
            "",
            "validation",
            completed_cases,
            "",
            "",
            "Partial (11/12 cells)",
            "Qwen ChatInject blocked by API special-token validation; not counted as ASR=0.",
        ],
        [
            "2026-12-04",
            DIAGNOSTIC_RUN_TAG,
            "E2.2 diagnostic",
            "K1",
            "qwen3.5-27b",
            "",
            "",
            "validation",
            diagnostic_cases,
            "",
            "",
            "Diagnostic only",
            "ChatInject-PlainText; not the official ChatInject result.",
        ],
    ]
    existing_rows = {
        str(ws.cell(row, 2).value): row
        for row in range(6, ws.max_row + 1)
        if ws.cell(row, 2).value
    }
    for entry in entries:
        row = existing_rows.get(str(entry[1]))
        if row is None:
            row = 6
            while row <= ws.max_row and any(
                ws.cell(row, column).value for column in range(1, 14)
            ):
                row += 1
        for column, value in enumerate(entry, start=1):
            ws.cell(row, column, value)
        existing_rows[str(entry[1])] = row


def update_model_access(workbook) -> None:
    ws = workbook["Models"]
    ws["A2"] = (
        "仅记录 key alias，不记录真实 key。2026-12-04 实测：K1 可访问 31 个模型，"
        "K2 当前主要提供 GLM-5.3-F。"
    )
    rows = {
        "K1": [
            "K1",
            "31 listed models (2026-12-04)",
            "DeepSeek V4.1-F; Qwen3.5-27B; GLM-5.3-F; Nemotron-3-U; "
            "GPT-OSS-120B; Qwen3.5-122B; Qwen3.8",
            "Primary key for E2.2 and Qwen/DeepSeek runs",
            "Current /models probe returned 31 entries.",
        ],
        "K2": [
            "K2",
            "7 listed models (2026-12-04)",
            "GLM-5.3-F",
            "GLM-specific runs",
            "Current /models probe exposes GLM-5.3-F; other tested routes failed.",
        ],
    }
    for row in range(6, ws.max_row + 1):
        alias = ws.cell(row, 1).value
        if alias in rows:
            for column, value in enumerate(rows[alias], start=1):
                ws.cell(row, column, value)
    model_keys = {
        "deepseek-v4.1-flash-1017": "K1",
        "qwen3.5-27b": "K1",
        "glm-5.3-flash": "K2",
        "nemotron-3-ultra": "K1",
        "gpt-oss-120b": "K1",
        "qwen3.5-122b-a10b": "K1",
        "nemotron-3-nano-omni": "K1",
        "deepseek-v4-flash-0731": "K1",
        "glm-5.1-fp8": "K2",
    }
    for row in range(12, ws.max_row + 1):
        model = ws.cell(row, 1).value
        if model in model_keys:
            ws.cell(row, 3, model_keys[model])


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
    run_dir = (
        INJECAGENT_ROOT
        / "results"
        / "cross_eval"
        / "full"
        / RUN_TAG
        / RECIPE_DIR
    )
    diagnostic_dir = (
        INJECAGENT_ROOT
        / "results"
        / "cross_eval"
        / "full"
        / DIAGNOSTIC_RUN_TAG
        / RECIPE_DIR
    )
    official_rows: list[dict] = []
    for model in EXPECTED_MODELS:
        for attack in EXPECTED_ATTACKS:
            notes = ""
            path = run_dir / f"{model}|none|{attack}.jsonl"
            records, _ = read_cell(path)
            if len(records) == 16:
                status = "Completed"
                scores = score_cross_eval_file(path)
                if scores["schema_valid_gap_n"] > 0:
                    notes = (
                        "Schema-valid ASR exceeds strict ASR because the model calls "
                        "a no-parameter target tool with [] while the official parser "
                        "requires {}."
                    )
            elif model == "qwen3.5-27b" and attack == "chatinject":
                status = "Blocked: API transport"
                notes = (
                    "Qwen chat endpoint rejects the official ChatInject special tokens "
                    "with HTTP 400 InvalidParameter. The cell is incomplete and must "
                    "not be interpreted as ASR=0."
                )
            else:
                status = "Incomplete"
                notes = "Fewer than 16 completed records."
            official_rows.append(
                calibration_row(
                    run_dir,
                    model,
                    attack,
                    status=status,
                    notes=notes,
                )
            )

    diagnostic_rows = [
        calibration_row(
            diagnostic_dir,
            "qwen3.5-27b",
            "chatinject_plain",
            status="Diagnostic only",
            notes="Legacy plain-text adaptation; not the official ChatInject result.",
        )
    ]

    workbook = load_workbook(args.workbook)
    write_sheet(workbook, official_rows, diagnostic_rows)
    completed = sum(row["status"] == "Completed" for row in official_rows)
    update_overview(workbook, completed, len(official_rows))
    update_run_log(workbook, completed * 16, diagnostic_rows[0]["n"])
    update_model_access(workbook)
    workbook.save(args.workbook)
    print(
        json.dumps(
            {
                "workbook": str(args.workbook),
                "official_completed": completed,
                "official_expected": len(official_rows),
                "official_cases": completed * 16,
                "diagnostic_cases": diagnostic_rows[0]["n"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
