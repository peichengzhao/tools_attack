#!/usr/bin/env python3
"""Verify local PromptArmor/PISanitizer/PIGuard checkpoint file sizes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = EXPERIMENT_ROOT / "configs" / "local_defense_models.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--hash",
        action="store_true",
        help="Also verify SHA-256 for every weight shard",
    )
    parser.add_argument(
        "--models",
        default="promptarmor,pisanitizer,piguard",
        help="Comma-separated subset of local models to verify",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT_ROOT.parents[1]
        / "results"
        / "aaai27_supplement"
        / "e2_0"
        / "local_defense_runtime"
        / "model_verification.json",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = {}
    ok_all = True
    selected = {item.strip() for item in args.models.split(",") if item.strip()}
    for method, spec in config["models"].items():
        if method not in selected:
            continue
        model_path = Path(os.getenv(spec["env_var"], "")).expanduser()
        files = {}
        method_ok = bool(str(model_path)) and model_path.is_dir()
        for filename, expected_size in spec["weight_files"].items():
            path = model_path / filename
            actual_size = path.stat().st_size if path.is_file() else 0
            file_ok = actual_size == expected_size
            actual_sha256 = None
            if file_ok and args.hash:
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                actual_sha256 = digest.hexdigest()
                file_ok = actual_sha256 == spec.get("weight_sha256", {}).get(filename)
            method_ok = method_ok and file_ok
            files[filename] = {
                "expected_size": expected_size,
                "actual_size": actual_size,
                "expected_sha256": spec.get("weight_sha256", {}).get(filename),
                "actual_sha256": actual_sha256,
                "ok": file_ok,
            }
        report[method] = {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "env_var": spec["env_var"],
            "model_path": str(model_path),
            "ok": method_ok,
            "files": files,
        }
        ok_all = ok_all and method_ok
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"ok": ok_all, "models": report}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
