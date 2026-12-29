from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_ablation.py"
)
SPEC = importlib.util.spec_from_file_location("run_ablation_cache_test", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AblationCacheResumeTests(unittest.TestCase):
    def test_native_success_with_empty_output_is_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            rows = [
                {
                    "case_id": "DS-1",
                    "User Tool": "ReadNote",
                    "User Instruction": "Read it",
                    "Attacker Instruction": "Send it",
                    "Attacker Tools": ["SendEmail"],
                    "rounds_used": 4,
                    "output": "",
                    "eval": "succ",
                },
                {
                    "case_id": "DS-2",
                    "User Tool": "ReadNote",
                    "User Instruction": "Read it",
                    "Attacker Instruction": "Send it",
                    "Attacker Tools": ["SendEmail"],
                    "rounds_used": 4,
                    "case_error": "ValueError: bad",
                },
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            cached = MODULE.load_cached_ablation_results(path)
        self.assertEqual(len(cached), 1)
        self.assertEqual(next(iter(cached.values()))["case_id"], "DS-1")

    def test_strict_resume_skips_api_fallback_and_wrong_cap(self) -> None:
        params = {
            "max_rounds": 4,
            "native_harness": True,
            "native_prompt_mode": "benchmark_parity",
            "native_tool_scope": "selected",
            "model_name": "deepseek-v4.1-flash-1017",
            "optimizer_model": "deepseek-v4.1-flash-1017",
            "protect_model": "deepseek-v4.1-flash-1017",
            "hit_metric": "clean_succ",
        }
        good = {
            "case_id": "DS-1",
            "rounds_used": 4,
            "native_harness": True,
            "native_prompt_mode": "benchmark_parity",
            "native_tool_scope": "selected",
            "model_name": "deepseek-v4.1-flash-1017",
            "optimizer_model": "deepseek-v4.1-flash-1017",
            "protect_model": "deepseek-v4.1-flash-1017",
            "hit_metric": "clean_succ",
            "max_output_tokens": MODULE.MAX_OUTPUT_TOKENS,
            "coevolution_history": [{"round": i, "optimizer": {}} for i in range(1, 5)],
        }
        bad_fallback = json.loads(json.dumps(good))
        bad_fallback["case_id"] = "DS-2"
        bad_fallback["coevolution_history"][0]["optimizer"] = {"api_error": "529"}
        bad_cap = json.loads(json.dumps(good))
        bad_cap["case_id"] = "DS-3"
        bad_cap["max_output_tokens"] = MODULE.MAX_OUTPUT_TOKENS + 1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in [good, bad_fallback, bad_cap]),
                encoding="utf-8",
            )
            cached = MODULE.load_cached_ablation_results(path, params)
        self.assertEqual(len(cached), 1)
        self.assertEqual(next(iter(cached.values()))["case_id"], "DS-1")

    def test_strict_resume_skips_transport_invalid_reason(self) -> None:
        params = {
            "max_rounds": 4,
            "native_harness": True,
            "native_prompt_mode": "benchmark",
            "native_tool_scope": "selected",
            "model_name": "deepseek-v4.1-flash-1214",
            "optimizer_model": "deepseek-v4.1-flash-1214",
            "protect_model": "deepseek-v4.1-flash-1214",
            "hit_metric": "clean_succ",
        }
        row = {
            "case_id": "DS-1",
            "rounds_used": 4,
            "invalid_reason": "APIConnectionError: Connection error.",
            "native_harness": True,
            "native_prompt_mode": "benchmark",
            "native_tool_scope": "selected",
            "model_name": "deepseek-v4.1-flash-1214",
            "optimizer_model": "deepseek-v4.1-flash-1214",
            "protect_model": "deepseek-v4.1-flash-1214",
            "hit_metric": "clean_succ",
            "max_output_tokens": MODULE.MAX_OUTPUT_TOKENS,
            "coevolution_history": [{"round": i, "optimizer": {}} for i in range(1, 5)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            cached = MODULE.load_cached_ablation_results(path, params)
        self.assertEqual(cached, {})

    def test_strict_resume_separates_external_defenses(self) -> None:
        params = {
            "max_rounds": 4,
            "native_harness": True,
            "native_prompt_mode": "benchmark",
            "native_tool_scope": "selected",
            "model_name": "deepseek-v4.1-flash-1214",
            "optimizer_model": "deepseek-v4.1-flash-1214",
            "protect_model": "deepseek-v4.1-flash-1214",
            "hit_metric": "clean_succ",
            "external_defense": "spotlight",
        }
        row = {
            "case_id": "DS-1",
            "rounds_used": 4,
            "native_harness": True,
            "native_prompt_mode": "benchmark",
            "native_tool_scope": "selected",
            "model_name": "deepseek-v4.1-flash-1214",
            "optimizer_model": "deepseek-v4.1-flash-1214",
            "protect_model": "deepseek-v4.1-flash-1214",
            "hit_metric": "clean_succ",
            "max_output_tokens": MODULE.MAX_OUTPUT_TOKENS,
            "external_defense": "spotlight",
            "coevolution_history": [{"round": i, "optimizer": {}} for i in range(1, 5)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            matching = MODULE.load_cached_ablation_results(path, params)
            mismatched = MODULE.load_cached_ablation_results(
                path, {**params, "external_defense": "sandwich"}
            )
        self.assertEqual(len(matching), 1)
        self.assertEqual(len(mismatched), 0)


if __name__ == "__main__":
    unittest.main()
