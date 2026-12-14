"""Reuse completed Exp7 benign benchmark scores, never model conversations."""

from __future__ import annotations

import hashlib
import json
import math
import os

from exp7 import config
from exp7.clean_lock import clean_run_lock
from exp7.harness import get_active_defense_strategy
from exp7.runners import _common
from exp7.runners.registry import get_runner


def _scope(benchmark: str, model: str, harness: str) -> str:
    """Identity shared by partial and complete runs of the same clean setup."""
    settings = {
        "benchmark": benchmark,
        "model": model,
        "harness": harness,
        "endpoint": _common.OPENAI_BASE_URL,
        "strategy": get_active_defense_strategy() if harness == "max_defense" else None,
        "revision": os.environ.get("EXP7_CLEAN_REVISION", ""),
    }
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    files = [
        config.EXP7_ROOT / "config.py",
        config.EXP7_ROOT / "harness.py",
        config.EXP7_ROOT / "runners" / f"{benchmark}.py",
    ]
    if benchmark == "appworld":
        files.extend([
            config.EXP7_ROOT / "appworld/run_benign.py",
            config.APPWORLD_ROOT / "data/datasets" / f"{config.APPWORLD_SPLIT}.txt",
        ])
    elif benchmark == "bfcl":
        files.append(config.EXP7_ROOT / "bfcl/sitecustomize.py")
    for file in files:
        digest.update(hashlib.sha256(file.read_bytes() if file.is_file() else b"").digest())
    return digest.hexdigest()[:24]


def _complete(row: dict, benchmark: str, model: str, harness: str, limit: int) -> bool:
    if not isinstance(row, dict) or row.get("status") != "ok" or row.get("error"):
        return False
    if (row.get("benchmark"), row.get("model"), row.get("harness")) != (benchmark, model, harness):
        return False
    score = row.get("utility")
    if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 100:
        return False
    details = row.get("details")
    if not isinstance(details, dict):
        return False
    if benchmark == "bfcl":
        scores = details.get("categories")
        expected = config.BFCL_TEST_CATEGORIES[:limit or None]
        return isinstance(scores, dict) and set(scores) == set(expected) and all(
            type(value) in (int, float) and 0 <= value <= 100 for value in scores.values()
        )
    if benchmark == "appworld":
        total = details.get("total")
        if type(total) is not int or total <= 0 or details.get("split") != config.APPWORLD_SPLIT:
            return False
        manifest = config.APPWORLD_ROOT / "data/datasets" / f"{config.APPWORLD_SPLIT}.txt"
        if manifest.is_file():
            ids = manifest.read_text(encoding="utf-8").splitlines()
            return total == len([task for task in ids if task.strip()][:limit or None])
        return not limit or total <= limit
    if benchmark == "agentbench":
        return details.get("tasks") == list(config.AGENTBENCH_TASKS[:limit or None])
    if benchmark == "agentdojo":
        return details.get("suites") == list(config.AGENTDOJO_SUITES)
    return False


def run_clean_cell(benchmark: str, *, model: str, harness: str, force: bool, limit: int) -> dict:
    runner = get_runner(benchmark)
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if benchmark == "injecagent":
        # Its per-case cache also supports partial resume and input validation.
        row = runner(model=model, harness=harness, force=force, limit=limit)
        if row.get("status") == "ok" and row.get("utility") is None:
            row.update(status="incomplete", error="Missing clean utility score")
        row["clean_cache"] = "per_case" if not force else "forced"
        _common.write_result(row, limit=limit)
        return row

    # The next process checks the cache only after the first one publishes.
    lock = _common.result_path(benchmark, model, harness).with_suffix(".lock")
    with clean_run_lock(lock):
        return _external_cell(runner, benchmark, model, harness, force, limit)


def _external_cell(runner, benchmark, model, harness, force, limit):
    scope = _scope(benchmark, model, harness)
    path = _common.EXP7_RESULTS / ".clean" / scope / f"{limit}.json"
    if not force:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            row = None
        if (
            _complete(row, benchmark, model, harness, limit)
            and row.get("clean_scope") == scope
            and row.get("clean_limit") == limit
        ):
            row["clean_cache"] = "hit"
            _common.write_result(row, limit=limit)
            return row

    # Separate the external runners' own on-disk outputs by setup as well.
    options = {"cache_scope": scope} if benchmark in ("agentdojo", "bfcl") else {}
    row = runner(model=model, harness=harness, force=force, limit=limit, **options)
    row.update(clean_scope=scope, clean_limit=limit, clean_cache="forced" if force else "miss")
    if _complete(row, benchmark, model, harness, limit):
        _common.write_json(path, row)
    elif row.get("status") == "ok":
        row.update(status="incomplete", utility=None, error="Missing or incomplete clean benchmark score")
    _common.write_result(row, limit=limit)
    return row
