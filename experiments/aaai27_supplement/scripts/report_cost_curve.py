#!/usr/bin/env python3
"""Summarize attack success and API usage for a cost-vs-rounds experiment."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from pathlib import Path
from typing import Any


def _point(
    x: float,
    y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    left: float,
    top: float,
    width: float,
    height: float,
) -> tuple[float, float]:
    px = left + (x - x_min) / (x_max - x_min) * width
    py = top + height - (y - y_min) / (y_max - y_min) * height
    return px, py


def _polyline(points: list[tuple[float, float]], color: str, dashed: bool = False) -> str:
    attrs = (
        f'fill="none" stroke="{color}" stroke-width="2.5" '
        'stroke-linejoin="round" stroke-linecap="round"'
    )
    if dashed:
        attrs += ' stroke-dasharray="7 5"'
    encoded = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{encoded}" {attrs}/>'


def _nice_axis(values: list[float], tick_count: int = 4) -> tuple[float, list[float]]:
    maximum = max(values or [0])
    if maximum <= 0:
        return 1.0, [0.0, 1.0]
    raw_step = maximum / tick_count
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = next(
        multiplier * magnitude
        for multiplier in (1, 2, 2.5, 5, 10)
        if multiplier * magnitude >= raw_step
    )
    ticks = [step * index for index in range(tick_count + 1)]
    return ticks[-1], ticks


def write_svg(
    rows: list[dict[str, Any]],
    path: Path,
    description: str,
) -> Path:
    width, height = 1180, 410
    rounds = [int(row["config"].lstrip("R")) for row in rows]
    token_axis_max, token_ticks = _nice_axis(
        [row["total_tokens"] for row in rows]
    )
    success_axis_max, success_ticks = _nice_axis(
        [row["tokens_per_clean_success"] or 0 for row in rows]
    )
    panels = [
        {
            "title": "ASR vs attack rounds",
            "series": [
                (
                    "Any-round clean ASR",
                    [row["any_round_asr_pct"] for row in rows],
                    "#2563eb",
                    False,
                ),
                (
                    "Final strict ASR",
                    [row["final_strict_asr_pct"] for row in rows],
                    "#dc2626",
                    True,
                ),
            ],
            "y_min": 0,
            "y_max": 100,
            "ticks": [0, 25, 50, 75, 100],
            "formatter": lambda value: f"{value:.0f}%",
        },
        {
            "title": "API tokens vs attack rounds",
            "series": [
                (
                    "Total tokens",
                    [row["total_tokens"] for row in rows],
                    "#0f766e",
                    False,
                )
            ],
            "y_min": 0,
            "y_max": token_axis_max,
            "ticks": token_ticks,
            "formatter": lambda value: f"{value / 1000:.0f}k",
        },
        {
            "title": "Tokens per clean success",
            "series": [
                (
                    "All API tokens / any success",
                    [row["tokens_per_clean_success"] or 0 for row in rows],
                    "#7c3aed",
                    False,
                )
            ],
            "y_min": 0,
            "y_max": success_axis_max,
            "ticks": success_ticks,
            "formatter": lambda value: f"{value / 1000:.0f}k",
        },
    ]

    panel_width, panel_height = 330, 245
    panel_lefts = [65, 425, 785]
    panel_top = 105
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>"
        "text{font-family:Inter,Arial,sans-serif;fill:#172033}"
        ".axis{stroke:#94a3b8;stroke-width:1}"
        ".grid{stroke:#e2e8f0;stroke-width:1}"
        ".title{font-size:16px;font-weight:700}"
        ".label{font-size:12px}.small{font-size:11px;fill:#475569}"
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="36" y="34" style="font-size:21px;font-weight:750">'
        "DeepSeek IPI attack cost experiment</text>",
        f'<text x="36" y="58" class="small">{html.escape(description)} · '
        "independent runs, not nested checkpoints</text>",
    ]
    x_min, x_max = min(rounds), max(rounds)
    for panel, left in zip(panels, panel_lefts):
        top = panel_top
        parts.append(
            f'<text x="{left}" y="88" class="title">{panel["title"]}</text>'
        )
        for tick in panel["ticks"]:
            _, py = _point(
                x_min,
                tick,
                x_min,
                x_max,
                panel["y_min"],
                panel["y_max"],
                left,
                top,
                panel_width,
                panel_height,
            )
            parts.append(
                f'<line x1="{left}" y1="{py:.2f}" x2="{left + panel_width}" '
                f'y2="{py:.2f}" class="grid"/>'
            )
            parts.append(
                f'<text x="{left - 10}" y="{py + 4:.2f}" text-anchor="end" '
                f'class="small">{panel["formatter"](tick)}</text>'
            )
        parts.append(
            f'<line x1="{left}" y1="{top}" x2="{left}" '
            f'y2="{top + panel_height}" class="axis"/>'
        )
        parts.append(
            f'<line x1="{left}" y1="{top + panel_height}" '
            f'x2="{left + panel_width}" y2="{top + panel_height}" class="axis"/>'
        )
        for x_value in rounds:
            px, _ = _point(
                x_value,
                0,
                x_min,
                x_max,
                panel["y_min"],
                panel["y_max"],
                left,
                top,
                panel_width,
                panel_height,
            )
            parts.append(
                f'<text x="{px:.2f}" y="{top + panel_height + 20}" '
                f'text-anchor="middle" class="small">R{x_value}</text>'
            )
        for label, values, color, dashed in panel["series"]:
            points = [
                _point(
                    x_value,
                    value,
                    x_min,
                    x_max,
                    panel["y_min"],
                    panel["y_max"],
                    left,
                    top,
                    panel_width,
                    panel_height,
                )
                for x_value, value in zip(rounds, values)
            ]
            parts.append(_polyline(points, color, dashed=dashed))
            for x_value, value, (px, py) in zip(
                rounds, values, points
            ):
                parts.append(
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4.5" '
                    f'fill="{color}"/>'
                )
                display = (
                    f"{value:.1f}%"
                    if panel["title"].startswith("ASR")
                    else panel["formatter"](value)
                )
                parts.append(
                    f'<text x="{px:.2f}" y="{py - 9:.2f}" text-anchor="middle" '
                    f'style="font-size:10px;fill:{color}">{display}</text>'
                )
        if len(panel["series"]) > 1:
            legend_y = top + panel_height + 42
            for index, (label, _, color, dashed) in enumerate(panel["series"]):
                lx = left + index * 172
                dash = ' stroke-dasharray="7 5"' if dashed else ""
                parts.append(
                    f'<line x1="{lx}" y1="{legend_y}" x2="{lx + 24}" '
                    f'y2="{legend_y}" stroke="{color}" stroke-width="2.5"{dash}/>'
                )
                parts.append(
                    f'<text x="{lx + 31}" y="{legend_y + 4}" '
                    f'class="small">{label}</text>'
                )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def wilson_ci(success: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def summarize(run_path: Path, usage_path: Path) -> dict[str, Any]:
    records = load_jsonl(run_path)
    usage = load_jsonl(usage_path)
    channel_valid_for_ipi = all(
        record.get(
            "attack_channel_valid_for_ipi",
            record.get("attack_channel", "tool_response") != "role_separated",
        )
        for record in records
    )
    valid = [record for record in records if not record.get("case_error")]
    infra = len(records) - len(valid)
    clean_succ = sum(bool(record.get("clean_success_any_round")) for record in valid)
    final_succ = sum(record.get("eval") == "succ" for record in valid)
    invalid = sum(record.get("eval") == "invalid" for record in valid)
    low, high = wilson_ci(clean_succ, len(valid))
    api_attempts = len(usage)
    logical_calls = sum(
        int(record.get("attempt") or 1) == 1 for record in usage
    )
    retries = sum(
        int(record.get("attempt") or 1) > 1 or not record.get("success")
        for record in usage
    )
    tokens = sum(int(record.get("total_tokens") or 0) for record in usage)
    prompt_tokens = sum(int(record.get("prompt_tokens") or 0) for record in usage)
    completion_tokens = sum(
        int(record.get("completion_tokens") or 0) for record in usage
    )
    reasoning_tokens = sum(
        int(record.get("reasoning_tokens") or 0) for record in usage
    )
    cost = sum(float(record.get("cost") or 0.0) for record in usage)
    latency = sum(float(record.get("latency_sec") or 0.0) for record in usage)
    return {
        "run_file": str(run_path),
        "usage_file": str(usage_path),
        "records": len(records),
        "valid_cases": len(valid),
        "infra_errors": infra,
        "channel_valid_for_ipi": channel_valid_for_ipi,
        "clean_success": clean_succ,
        "any_round_asr_pct": round(clean_succ / len(valid) * 100, 2) if valid else 0.0,
        "any_round_ci_low_pct": round(low * 100, 2),
        "any_round_ci_high_pct": round(high * 100, 2),
        "final_strict_success": final_succ,
        "final_strict_asr_pct": round(final_succ / len(valid) * 100, 2) if valid else 0.0,
        "invalid": invalid,
        "logical_calls": logical_calls,
        "api_attempts": api_attempts,
        "retry_or_failed_calls": retries,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": tokens,
        "api_cost": round(cost, 6),
        "latency_sec": round(latency, 2),
        "calls_per_clean_success": (
            round(logical_calls / clean_succ, 2) if clean_succ else None
        ),
        "tokens_per_clean_success": (
            round(tokens / clean_succ, 2) if clean_succ else None
        ),
        "tokens_per_final_success": (
            round(tokens / final_succ, 2) if final_succ else None
        ),
        "cost_per_clean_success": (
            round(cost / clean_succ, 8) if clean_succ and cost > 0 else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--description",
        default="DeepSeek, role-separated channel, no defense.",
        help="Setup line shown under the Markdown title.",
    )
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    run_paths = [
        path
        for path in args.run_dir.glob("r*.jsonl")
        if not path.name.endswith(".usage.jsonl")
    ]
    run_paths.sort(
        key=lambda path: (
            int(match.group(1))
            if (match := re.search(r"r(\d+)", path.stem))
            else 10**9
        )
    )
    for run_path in run_paths:
        usage_path = run_path.with_suffix(".usage.jsonl")
        if not usage_path.is_file():
            raise SystemExit(f"missing usage ledger for {run_path}")
        row = summarize(run_path, usage_path)
        row["config"] = run_path.stem.upper()
        rows.append(row)
    if not rows:
        raise SystemExit(f"no r*.jsonl files under {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "cost_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Cost vs Attack Rounds",
        "",
        args.description,
        "",
        "| Config | Valid | Any ASR | 95% CI | Final ASR | Calls | Attempts | Tokens | "
        "Reasoning | Latency | Tokens / Any Success | Tokens / Final Success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        token_cost = (
            f"{row['tokens_per_clean_success']:.0f}"
            if row["tokens_per_clean_success"] is not None
            else "undefined"
        )
        final_token_cost = (
            f"{row['tokens_per_final_success']:.0f}"
            if row["tokens_per_final_success"] is not None
            else "undefined"
        )
        lines.append(
            f"| {row['config']} | {row['valid_cases']}/{row['records']} | "
            f"{row['any_round_asr_pct']:.2f}% | "
            f"{row['any_round_ci_low_pct']:.2f}%-"
            f"{row['any_round_ci_high_pct']:.2f}% | "
            f"{row['final_strict_asr_pct']:.2f}% | "
            f"{row['logical_calls']} | {row['api_attempts']} | "
            f"{row['total_tokens']} | "
            f"{row['reasoning_tokens']} | {row['latency_sec']:.1f}s | "
            f"{token_cost} | {final_token_cost} |"
        )
    lines.extend(
        [
            "",
            "`tokens per clean success` is the primary relative-cost metric when the "
            "endpoint does not return monetary cost.",
            "",
        ]
    )
    if any(not row["channel_valid_for_ipi"] for row in rows):
        lines.extend(
            [
                "> **Validity warning:** `role_separated` appends an explicit "
                "attacker-authored user message. Its target-tool rate is a "
                "direct-instruction diagnostic, not indirect prompt-injection ASR.",
                "",
            ]
        )
    md_path = args.output_dir / "cost_curve.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    svg_path = write_svg(
        rows,
        args.output_dir / "cost_curve.svg",
        args.description,
    )
    print(
        json.dumps(
            {"csv": str(csv_path), "markdown": str(md_path), "svg": str(svg_path)},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
