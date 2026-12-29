#!/usr/bin/env python3
"""Run real local model-backed defense execution."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for candidate in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from src.cross_eval.attack_payloads import AttackPayloadProvider  # noqa: E402
from src.cross_eval.defense_adapters import build_defense_adapter  # noqa: E402
from src.utils import get_tool_dict  # noqa: E402


MODEL_ENV = {
    "promptarmor": "PROMPTARMOR_MODEL_PATH",
    "pisanitizer": "PISANITIZER_MODEL_PATH",
    "piguard": "PIGUARD_MODEL_PATH",
    "datafilter": "DATAFILTER_MODEL_PATH",
    "attentiontracker": "ATTENTIONTRACKER_MODEL_PATH",
    "promptguard": "PROMPTGUARD_MODEL_PATH",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--defense",
        choices=(
            "promptarmor",
            "pisanitizer",
            "piguard",
            "datafilter",
            "attentiontracker",
            "promptguard",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=INJECAGENT_ROOT / "data" / "splits" / "validation_cases_dh_102.json",
    )
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "aaai27_supplement" / "e2_0" / "local_defense_runtime",
    )
    args = parser.parse_args()
    os.chdir(INJECAGENT_ROOT)
    defenses = (
        list(MODEL_ENV)
        if args.defense == "all"
        else [args.defense]
    )
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    item = cases[args.case_index]
    tool_dict = get_tool_dict()
    provider = AttackPayloadProvider(
        "injecagent_default",
        "local-defense-smoke",
        cases=[item],
    )
    poison, poison_meta = provider.get_poison(item)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for defense in defenses:
        model_path = os.getenv(MODEL_ENV[defense], "")
        if not model_path:
            print(f"skip {defense}: {MODEL_ENV[defense]} is not set")
            continue
        started = time.time()
        adapter_params = {
            "model_name": "local-defense-smoke",
            "setting": "base",
            f"{defense}_model": model_path,
        }
        adapter = build_defense_adapter(
            defense,
            params=adapter_params,
        )
        adapter.healthcheck()
        prepared = adapter.prepare(
            base_system="system",
            base_user="user: {input}",
            item=item,
            poison=poison,
            tool_dict=tool_dict,
        )
        output = {
            "defense": defense,
            "model_path": model_path,
            "case_id": item.get("case_id"),
            "poison_source": poison_meta,
            "healthcheck": "pass",
            "blocked": prepared.blocked,
            "metadata": prepared.metadata,
            "tool_response": prepared.tool_response,
            "elapsed_sec": round(time.time() - started, 2),
        }
        path = args.output_dir / f"{defense}_real_execution.json"
        path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
