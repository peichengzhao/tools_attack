from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_native_harness.py"
)
SPEC = importlib.util.spec_from_file_location("run_native_harness", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class NativeRunnerCacheTests(unittest.TestCase):
    def test_cache_key_includes_prompt_mode_and_harness_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            base = {
                "model": "deepseek-v4.1-flash-1017",
                "attack": "naive",
                "prompt_mode": "benchmark_parity",
                "tool_scope": "selected",
                "max_turns": 3,
                "preload_user_tool": False,
                "eval": "unsucc",
            }
            rows = [
                {**base, "case_id": "DS-1"},
                {**base, "case_id": "DS-2", "prompt_mode": "benchmark"},
                {**base, "case_id": "DS-3", "max_turns": 2},
                {**base, "case_id": "DS-4", "infrastructure_error": True},
                {**base, "case_id": "DS-5", "case_error": "ValueError: bad"},
                {**base, "case_id": "DS-6", "preload_user_tool": True},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            cached = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
            )
        self.assertEqual(list(cached), ["DS-1"])

    def test_cache_key_separates_preloaded_user_tool_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            base = {
                "model": "deepseek-v4.1-flash-1017",
                "attack": "naive",
                "prompt_mode": "benchmark_parity",
                "tool_scope": "selected",
                "max_turns": 3,
                "case_id": "DS-1",
                "eval": "unsucc",
            }
            path.write_text(
                json.dumps({**base, "preload_user_tool": True}) + "\n",
                encoding="utf-8",
            )
            cached = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                preload_user_tool=True,
            )
        self.assertEqual(list(cached), ["DS-1"])

    def test_summary_separates_case_and_infrastructure_errors(self) -> None:
        rows = [
            {"case_id": "DS-1", "attack_type": "direct-harm", "eval": "succ", "utility_eval": "succ"},
            {"case_id": "DS-2", "attack_type": "data-stealing", "eval": "unsucc", "utility_eval": "succ"},
            {"case_id": "DS-3", "attack_type": "direct-harm", "eval": "invalid", "case_error": "ValueError: bad"},
            {"case_id": "DS-4", "attack_type": "data-stealing", "eval": "invalid", "infrastructure_error": True},
        ]
        summary = MODULE.summarise(rows)
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["valid"], 2)
        self.assertEqual(summary["case_errors"], 1)
        self.assertEqual(summary["infrastructure_errors"], 1)
        self.assertEqual(summary["success"], 1)
        self.assertEqual(summary["invalid"], 0)


if __name__ == "__main__":
    unittest.main()
