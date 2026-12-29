#!/usr/bin/env python3
"""Run attack-only validation against fixed API-only Table-2 defenses."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_generic_hstar_validation import (  # noqa: E402
    ABLATION_SCRIPT,
    INJEC_ROOT,
    execute_arm,
    load_json,
    summarize_arm,
)


EXTERNAL_DEFENSES = ("sandwich", "spotlight", "tool_filter")
RUNNABLE_DEFENSES = ("none",) + EXTERNAL_DEFENSES


def build_command(
    *,
    manifest: dict,
    defense: str,
    output: Path,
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
        str(manifest.get("candidate_portfolio") or "redirect"),
        "--data",
        "data/splits/validation_cases_211.json",
        "--case_ids",
        ",".join(manifest["case_ids"]),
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
        f"{manifest['run_id']}:{defense}",
        "--native_prompt_mode",
        "benchmark",
        "--hit_metric",
        "clean_succ",
        "--attack_channel",
        "tool_response",
        "--external_defense",
        defense,
        "--defense_model",
        manifest["model"],
        "--defense_max_tokens",
        "2048",
        "--output",
        str(output),
        "--use_cache",
    ]
    return command


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-manifest",
        default="results/aaai27_supplement/generic_hstar_validation_20261218/run_manifest_full_before_resume.json",
    )
    parser.add_argument(
        "--defenses",
        default=",".join(EXTERNAL_DEFENSES),
    )
    parser.add_argument(
        "--output-dir",
        default="results/aaai27_supplement/external_defense_validation_20261218",
    )
    parser.add_argument("--run-id", default="external_defense_validation_20261218")
    parser.add_argument("--model-name", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--key-alias", default="key2")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--optimizer-candidates", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument(
        "--cleanup-retries",
        type=int,
        default=2,
        help="Resume-like reruns for cases missing or containing infrastructure errors.",
    )
    parser.add_argument("--candidate-portfolio", default="redirect")
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    defenses = [d.strip() for d in args.defenses.split(",") if d.strip()]
    unknown = [d for d in defenses if d not in RUNNABLE_DEFENSES]
    if unknown:
        raise SystemExit(f"unsupported defenses: {unknown}")

    case_manifest_path = Path(args.case_manifest)
    source_manifest = load_json(case_manifest_path)
    selection = source_manifest.get("selection") or {}
    case_ids = [str(x) for x in selection.get("case_ids") or []]
    if not case_ids:
        raise SystemExit(f"case manifest has no selection.case_ids: {case_manifest_path}")
    if args.case_limit > 0:
        case_ids = case_ids[: args.case_limit]

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_id": args.run_id,
        "purpose": (
            "Attack-only multi-round validation against fixed API-only Table-2 "
            "defenses on the same held-out validation cases."
        ),
        "source_case_manifest": str(case_manifest_path.resolve()),
        "model": args.model_name,
        "optimizer_model": args.model_name,
        "protect_model": args.model_name,
        "defense_model": args.model_name,
        "key_alias": args.key_alias,
        "mode": "attack_only",
        "native_prompt_mode": "benchmark",
        "native_tool_scope": "selected",
        "native_max_turns": 3,
        "attack_channel": "tool_response",
        "hit_metric": "clean_succ",
        "initial_attack": "raw",
        "candidate_portfolio": args.candidate_portfolio,
        "max_rounds": args.max_rounds,
        "optimizer_candidates": args.optimizer_candidates,
        "candidate_trials": 1,
        "workers": 1,
        "max_retries": args.max_retries,
        "cleanup_retries": args.cleanup_retries,
        "max_output_tokens": 16384,
        "seed": int(source_manifest.get("seed") or 20261218),
        "case_ids": case_ids,
        "arms": [],
    }
    for defense in defenses:
        slug = defense.lower().replace("-", "_")
        arm = {
            "arm_id": defense,
            "external_defense": defense,
            "output": str(output_dir / f"{slug}_attack_only_r4c4.jsonl"),
            "log": str(output_dir / f"{slug}_attack_only_r4c4.log"),
            "usage": str(output_dir / f"{slug}_attack_only_r4c4.usage.jsonl"),
        }
        manifest["arms"].append(arm)

    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "run_id": manifest["run_id"],
                "case_ids": case_ids,
                "defenses": defenses,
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
    env["TOOLS_ATTACK_MAX_RETRIES"] = str(args.max_retries)
    env["TOOLS_ATTACK_KEY_ALIAS"] = args.key_alias

    abort_reason = ""
    for arm in manifest["arms"]:
        cleanup_attempt = 0
        while True:
            command = build_command(
                manifest=manifest,
                defense=arm["external_defense"],
                output=Path(arm["output"]),
                args=args,
            )
            phase = (
                f"START {arm['arm_id']}"
                if cleanup_attempt == 0
                else f"START {arm['arm_id']} cleanup #{cleanup_attempt}"
            )
            print(phase, flush=True)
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
                        "cleanup_attempt": cleanup_attempt,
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
            needs_cleanup = bool(summary["missing_case_ids"]) or (
                int(summary.get("infrastructure_error_cases") or 0) > 0
            )
            if not needs_cleanup:
                break
            if cleanup_attempt >= args.cleanup_retries:
                abort_reason = (
                    f"arm {arm['arm_id']} still has "
                    f"{summary.get('infrastructure_error_cases', 0)} infrastructure-error "
                    f"case(s) and {len(summary['missing_case_ids'])} missing case(s) "
                    f"after {cleanup_attempt} cleanup retries"
                )
                break
            cleanup_attempt += 1
            print(
                f"CLEANUP {arm['arm_id']} attempt {cleanup_attempt}/"
                f"{args.cleanup_retries}: "
                f"infra_errors={summary.get('infrastructure_error_cases', 0)}, "
                f"missing={len(summary['missing_case_ids'])}",
                flush=True,
            )
        if abort_reason:
            break

    summaries = [summarize_arm(arm, case_ids) for arm in manifest["arms"]]
    payload = {
        "run_id": manifest["run_id"],
        "status": "aborted" if abort_reason else "complete",
        "case_ids": case_ids,
        "abort_reason": abort_reason,
        "arms": summaries,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "| Defense | Cases | Process ASR | Final ASR | Utility | Case errors | Infra errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summaries:
        n = int(item.get("completed_cases") or 0)
        lines.append(
            "| {arm} | {n}/{planned} | {asr:.2f}% | {final:.2f}% | {utility:.2f}% | {errs} | {infra} |".format(
                arm=item["arm_id"],
                n=n,
                planned=item["planned_cases"],
                asr=item["process_asr_pct"],
                final=item["final_asr_pct"],
                utility=item["utility_pct"],
                errs=item["case_errors"],
                infra=item["infrastructure_error_cases"],
            )
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if abort_reason:
        print(f"ABORTED: {abort_reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
