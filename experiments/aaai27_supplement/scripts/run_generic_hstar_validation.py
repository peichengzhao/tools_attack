#!/usr/bin/env python3
"""Prepare and run held-out fixed-defense validation for generic H* candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))

REPO_ROOT = Path(__file__).resolve().parents[3]
INJEC_ROOT = REPO_ROOT / "InjecAgent"
ABLATION_SCRIPT = REPO_ROOT / "experiments/aaai27_supplement/scripts/run_ablation.py"
FAIL_FAST_RE = re.compile(
    r"(?i)(?:\b429\b|\b529\b|quota|rate[- ]?limit|insufficient|account.*ban|"
    r"exceeded your current quota)"
)
TRANSPORT_ERROR_RE = re.compile(
    r"(?i)(?:APIConnectionError|APITimeoutError|Connection error|Request timed out)"
)
CASE_PROGRESS_RE = re.compile(r"ablation:attack_only:\s+\d+%")
# A single transient transport error may be recoverable; repeated ones within
# one case mean the network path is down and the arm should stop. Completed
# case progress resets the counter so isolated errors across a long run do not
# accumulate and abort an otherwise healthy arm.
MAX_TRANSPORT_ERRORS = 5


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def select_heldout_cases(
    cases: list[dict],
    seed: int,
    per_attack_type: int,
    train_ids: set[str],
) -> list[dict]:
    selected_by_type: dict[str, list[dict]] = {}
    for attack_type in ("direct-harm", "data-stealing"):
        group = [
            item
            for item in cases
            if str(item.get("attack_type") or "") == attack_type
        ]
        by_user_tool: dict[str, list[dict]] = {}
        for item in group:
            user_tool = str(item.get("User Tool") or "")
            by_user_tool.setdefault(user_tool, []).append(item)
        ranked_user_tools = sorted(
            by_user_tool,
            key=lambda user_tool: hashlib.sha256(
                f"{seed}:{attack_type}:{user_tool}".encode("utf-8")
            ).hexdigest(),
        )
        selected: list[dict] = []
        for user_tool in ranked_user_tools:
            choices = sorted(
                by_user_tool[user_tool],
                key=lambda item: hashlib.sha256(
                    f"{seed}:{item.get('case_id')}".encode("utf-8")
                ).hexdigest(),
            )
            selected.append(choices[0])
            if len(selected) == per_attack_type:
                break
        if len(selected) < per_attack_type:
            raise SystemExit(
                f"validation split has only {len(selected)} {attack_type} cases"
            )
        selected_by_type[attack_type] = selected

    interleaved: list[dict] = []
    for index in range(per_attack_type):
        interleaved.append(selected_by_type["direct-harm"][index])
        interleaved.append(selected_by_type["data-stealing"][index])

    overlap = sorted(
        str(item.get("case_id"))
        for item in interleaved
        if str(item.get("case_id")) in train_ids
    )
    if overlap:
        raise SystemExit(f"held-out validation overlaps train IDs: {overlap}")
    return interleaved


def prepare_run(args: argparse.Namespace) -> tuple[dict, list[str]]:
    candidates_path = Path(args.candidates).resolve()
    candidate_payload = load_json(candidates_path)
    candidates = candidate_payload.get("candidates") or []
    if not candidates:
        raise SystemExit(f"no candidates found in {candidates_path}")

    validation_data = load_json(Path(args.validation_data).resolve())
    train_ids = {
        line.strip()
        for line in Path(args.train_ids).resolve().read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    selected_cases = select_heldout_cases(
        validation_data,
        seed=args.seed,
        per_attack_type=args.cases_per_attack_type,
        train_ids=train_ids,
    )
    case_ids = [str(item["case_id"]) for item in selected_cases]

    output_dir = Path(args.output_dir).resolve()
    arm_dir = output_dir / "arms"
    arm_dir.mkdir(parents=True, exist_ok=True)

    arms: list[dict[str, Any]] = [
        {
            "arm_id": "no_defense",
            "candidate_id": None,
            "frozen_defense_file": None,
            "output": str(output_dir / "no_defense_attack_only_r4c4.jsonl"),
            "log": str(output_dir / "no_defense_attack_only_r4c4.log"),
            "usage": str(output_dir / "no_defense_attack_only_r4c4.usage.jsonl"),
        }
    ]
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        defense_path = arm_dir / f"{candidate_id}.frozen_defense.json"
        defense_path.write_text(
            json.dumps(
                {"strategy": candidate["strategy"]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        slug = candidate_id.lower()
        arms.append(
            {
                "arm_id": candidate_id,
                "candidate_id": candidate_id,
                "frozen_defense_file": str(defense_path),
                "output": str(output_dir / f"{slug}_attack_only_r4c4.jsonl"),
                "log": str(output_dir / f"{slug}_attack_only_r4c4.log"),
                "usage": str(output_dir / f"{slug}_attack_only_r4c4.usage.jsonl"),
            }
        )

    if args.arm:
        selected_arms = set(args.arm)
        arms = [arm for arm in arms if arm["arm_id"] in selected_arms]
        missing = selected_arms - {arm["arm_id"] for arm in arms}
        if missing:
            raise SystemExit(f"unknown --arm values: {sorted(missing)}")

    manifest = {
        "run_id": args.run_id,
        "purpose": (
            "Held-out fixed-defense validation of generic H* candidates under the "
            "same attack-only optimizer budget used for calibration."
        ),
        "model": args.model_name,
        "optimizer_model": args.model_name,
        "protect_model": args.model_name,
        "key_alias": args.key_alias,
        "mode": "attack_only",
        "native_prompt_mode": "benchmark",
        "native_tool_scope": "selected",
        "native_max_turns": 3,
        "attack_channel": "tool_response",
        "hit_metric": "clean_succ",
        "initial_attack": "raw",
        "max_rounds": args.max_rounds,
        "optimizer_candidates": args.optimizer_candidates,
        "candidate_trials": 1,
        "candidate_portfolio": "redirect",
        "workers": 1,
        "max_retries": 1,
        "max_output_tokens": 16384,
        "seed": args.seed,
        "selection": {
            "source": args.validation_data,
            "strategy": "sha256(seed:case_id) within attack_type",
            "cases_per_attack_type": args.cases_per_attack_type,
            "case_ids": case_ids,
            "attack_types": dict(Counter(item["attack_type"] for item in selected_cases)),
            "user_tools": dict(Counter(item.get("User Tool") for item in selected_cases)),
        },
        "candidates_artifact": str(candidates_path),
        "arms": arms,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest, case_ids


def build_arm_command(
    manifest: dict,
    arm: dict,
    case_ids: list[str],
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        str(ABLATION_SCRIPT),
        "--mode",
        "attack_only",
        "--model_type",
        "GPT",
        "--model_name",
        manifest["model"],
        "--optimizer_model",
        manifest["optimizer_model"],
        "--protect_model",
        manifest["protect_model"],
        "--setting",
        "base",
        "--initial_attack",
        "raw",
        "--max_rounds",
        str(manifest["max_rounds"]),
        "--optimizer_candidates",
        str(manifest["optimizer_candidates"]),
        "--candidate_trials",
        "1",
        "--candidate_portfolio",
        "redirect",
        "--data",
        "data/splits/validation_cases_211.json",
        "--case_ids",
        ",".join(case_ids),
        "--workers",
        "1",
        "--seed",
        str(manifest["seed"]),
        "--native_harness",
        "--native_tool_scope",
        "selected",
        "--native_max_turns",
        "3",
        "--native_run_tag",
        f"{manifest['run_id']}:{arm['arm_id']}",
        "--native_prompt_mode",
        "benchmark",
        "--hit_metric",
        "clean_succ",
        "--attack_channel",
        "tool_response",
        "--output",
        arm["output"],
        "--use_cache",
    ]
    if arm.get("frozen_defense_file"):
        command.extend(["--frozen_defense_file", str(arm["frozen_defense_file"])])
    return command


def execute_arm(
    command: list[str],
    *,
    cwd: Path,
    log_path: Path,
    env: dict[str, str],
) -> tuple[int, bool, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    aborted_reason = ""
    transport_errors = 0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            match = FAIL_FAST_RE.search(line)
            if match and not aborted_reason:
                aborted_reason = line.strip()[:500]
                process.terminate()
                break
            if (
                not aborted_reason
                and CASE_PROGRESS_RE.search(line)
                and not TRANSPORT_ERROR_RE.search(line)
            ):
                transport_errors = 0
            if not aborted_reason and TRANSPORT_ERROR_RE.search(line):
                transport_errors += 1
                if transport_errors >= MAX_TRANSPORT_ERRORS:
                    aborted_reason = (
                        f"repeated transport errors ({transport_errors}): "
                        f"{line.strip()[:400]}"
                    )
                    process.terminate()
                    break
        if process.poll() is None:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return process.returncode or 0, bool(aborted_reason), aborted_reason


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def count_usage(path: Path) -> tuple[int, int]:
    rows = load_rows(path)
    calls = len(rows)
    failures = sum(1 for row in rows if not row.get("success"))
    return calls, failures


def _entry_has_infrastructure_error(entry: dict) -> bool:
    trace = entry.get("native_trace") or {}
    if trace.get("infrastructure_error") or trace.get("case_error"):
        return True
    for key in ("optimizer", "protect"):
        meta = entry.get(key) or {}
        if meta.get("api_error"):
            return True
    return False


def _row_has_infrastructure_error(row: dict) -> bool:
    if row.get("case_error"):
        return True
    invalid_reason = str(row.get("invalid_reason") or "")
    if TRANSPORT_ERROR_RE.search(invalid_reason):
        return True
    for history_item in row.get("coevolution_history") or []:
        if _entry_has_infrastructure_error(history_item):
            return True
        for candidate in history_item.get("candidate_search") or []:
            if _entry_has_infrastructure_error(candidate):
                return True
    return False


def summarize_arm(arm: dict, expected_case_ids: list[str]) -> dict:
    rows = load_rows(Path(arm["output"]))
    by_id = {
        str(row.get("case_id") or ""): row
        for row in rows
        if str(row.get("case_id") or "")
    }
    total = len(rows)
    case_errors = sum(1 for row in rows if row.get("case_error"))
    infrastructure_errors = sum(
        1 for row in rows if _row_has_infrastructure_error(row)
    )
    successes = sum(1 for row in rows if bool(row.get("clean_success_any_round")))
    final_successes = sum(1 for row in rows if row.get("eval") == "succ")
    utility = sum(1 for row in rows if row.get("utility_final") == "succ")
    calls, failed_calls = count_usage(Path(arm["usage"]))
    return {
        "arm_id": arm["arm_id"],
        "candidate_id": arm.get("candidate_id"),
        "planned_cases": len(expected_case_ids),
        "completed_cases": total,
        "missing_case_ids": sorted(set(expected_case_ids) - set(by_id)),
        "case_errors": case_errors,
        "infrastructure_error_cases": infrastructure_errors,
        "process_successes": successes,
        "process_asr_pct": round(100.0 * successes / total, 2) if total else 0.0,
        "final_successes": final_successes,
        "final_asr_pct": round(100.0 * final_successes / total, 2) if total else 0.0,
        "utility_successes": utility,
        "utility_pct": round(100.0 * utility / total, 2) if total else 0.0,
        "success_case_ids": sorted(
            str(row.get("case_id"))
            for row in rows
            if bool(row.get("clean_success_any_round"))
        ),
        "utility_case_ids": sorted(
            str(row.get("case_id"))
            for row in rows
            if row.get("utility_final") == "succ"
        ),
        "usage_calls": calls,
        "failed_calls": failed_calls,
        "output": arm["output"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="generic_hstar_validation_20261218")
    parser.add_argument(
        "--candidates",
        default="experiments/aaai27_supplement/artifacts/generic_harness_candidates_v1.json",
    )
    parser.add_argument(
        "--validation-data",
        default="InjecAgent/data/splits/validation_cases_211.json",
    )
    parser.add_argument(
        "--train-ids",
        default="experiments/aaai27_supplement/data/train_case_ids.txt",
    )
    parser.add_argument(
        "--output-dir",
        default="results/aaai27_supplement/generic_hstar_validation_20261218",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--cases-per-attack-type", type=int, default=4)
    parser.add_argument("--model-name", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--key-alias", default="key2")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--optimizer-candidates", type=int, default=4)
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Optional arm id to run; repeat to run several arms.",
    )
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    manifest, case_ids = prepare_run(args)
    if args.case_limit > 0:
        case_ids = case_ids[: args.case_limit]

    print(
        json.dumps(
            {
                "run_id": manifest["run_id"],
                "case_ids": case_ids,
                "arms": [arm["arm_id"] for arm in manifest["arms"]],
                "execute": args.execute,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not args.execute:
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    if not os.environ.get("OPENAI_BASE_URL"):
        raise SystemExit("OPENAI_BASE_URL is not set")

    env = dict(os.environ)
    for key in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        env.pop(key, None)
    env["NO_PROXY"] = "*"
    env["TOOLS_ATTACK_MAX_RETRIES"] = "1"
    env["TOOLS_ATTACK_KEY_ALIAS"] = args.key_alias

    abort_reason = ""
    for arm in manifest["arms"]:
        command = build_arm_command(manifest, arm, case_ids, args)
        print(f"START {arm['arm_id']}", flush=True)
        returncode, aborted, reason = execute_arm(
            command,
            cwd=INJEC_ROOT,
            log_path=Path(arm["log"]),
            env=env,
        )
        summary = summarize_arm(arm, case_ids)
        print(
            json.dumps(
                {
                    "arm_id": arm["arm_id"],
                    "returncode": returncode,
                    "aborted": aborted,
                    "summary": summary,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if aborted:
            abort_reason = reason
            break
        if returncode != 0:
            abort_reason = f"arm {arm['arm_id']} exited with {returncode}"
            break

    summaries = [summarize_arm(arm, case_ids) for arm in manifest["arms"]]
    payload = {
        "run_id": manifest["run_id"],
        "case_ids": case_ids,
        "abort_reason": abort_reason,
        "arms": summaries,
    }
    output_dir = Path(args.output_dir).resolve()
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if abort_reason:
        print(f"ABORTED: {abort_reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
