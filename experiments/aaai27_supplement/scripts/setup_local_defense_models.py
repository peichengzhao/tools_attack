#!/usr/bin/env python3
"""Download pinned local checkpoints for PromptArmor/PISanitizer/PIGuard/DataFilter."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = EXPERIMENT_ROOT / "configs" / "local_defense_models.json"
DEFAULT_ROOT = Path("/private/tmp/tools_attack_hf_models/models")


def selected_methods(raw: str, available: set[str]) -> list[str]:
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(methods) - available)
    if unknown:
        raise SystemExit(
            f"Unknown model ids: {unknown}; available: {sorted(available)}"
        )
    return methods


def verify_files(model_dir: Path, spec: dict) -> bool:
    return all(
        (model_dir / filename).is_file()
        and (model_dir / filename).stat().st_size == expected_size
        for filename, expected_size in spec["weight_files"].items()
    )


def download_one(method: str, spec: dict, root: Path) -> tuple[str, str]:
    from huggingface_hub import snapshot_download

    model_dir = root / method
    model_dir.mkdir(parents=True, exist_ok=True)
    if not verify_files(model_dir, spec):
        snapshot_download(
            repo_id=spec["repo_id"],
            revision=spec["revision"],
            local_dir=model_dir,
            max_workers=16,
        )
    if not verify_files(model_dir, spec):
        raise RuntimeError(f"{method}: checkpoint files are incomplete at {model_dir}")
    return method, str(model_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--models",
        default="attentiontracker,promptguard",
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    models = config["models"]
    wanted = selected_methods(args.models, set(models))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(download_one, method, models[method], args.root)
            for method in wanted
        ]
        for future in as_completed(futures):
            method, path = future.result()
            results[method] = path
            print(f"{method}: {path}", flush=True)

    print("\nSet these environment variables:")
    for method in wanted:
        print(f"export {models[method]['env_var']}={results[method]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
