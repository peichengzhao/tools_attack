#!/usr/bin/env python3
"""Probe provider-side prompt-cache support for one or more models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src.llm_client import probe_prompt_cache  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model name to probe; may be repeated.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--prefix-repeats",
        type=int,
        default=120,
        help="Repeat count for the stable probe prefix (120 is about 1.7k tokens).",
    )
    args = parser.parse_args()

    results = [
        probe_prompt_cache(
            model,
            repeats=args.repeats,
            max_tokens=args.max_tokens,
            prefix_repeats=args.prefix_repeats,
        )
        for model in args.model
    ]
    print(
        json.dumps(
            {"prompt_cache_probes": results},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if all(result["supported"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
