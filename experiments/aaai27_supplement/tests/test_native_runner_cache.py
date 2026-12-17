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

    def test_cache_separates_external_frozen_artifact_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            base = {
                "model": "deepseek-v4.1-flash-1017",
                "attack": "ours_attack",
                "prompt_mode": "benchmark_parity",
                "tool_scope": "selected",
                "max_turns": 3,
                "preload_user_tool": False,
                "case_id": "DS-1",
                "eval": "unsucc",
            }
            path.write_text(
                json.dumps({**base, "ours_attack_sha256": "sha-a"}) + "\n",
                encoding="utf-8",
            )
            same = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                ours_attack_sha256="sha-a",
            )
            other = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                ours_attack_sha256="sha-b",
            )
        self.assertIn("DS-1", same)
        self.assertNotIn("DS-1", other)

    def test_ours_artifact_rejects_fallback_real_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.jsonl"
            good = {"case_id": "DS-1", "frozen_poison": "real poison", "frozen_rule_fallback": False}
            bad = {"case_id": "DS-2", "frozen_poison": "seed fallback", "frozen_rule_fallback": True}
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in (good, bad)),
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                MODULE.validate_ours_attack_artifact(
                    path, [{"case_id": "DS-1"}, {"case_id": "DS-2"}]
                )
        self.assertIn("fallback_records", str(ctx.exception))

    def test_ours_artifact_rejects_missing_requested_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "case_id": "DS-1",
                        "frozen_poison": "real poison",
                        "frozen_rule_fallback": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                MODULE.validate_ours_attack_artifact(
                    path, [{"case_id": "DS-1"}, {"case_id": "DS-2"}]
                )
        self.assertIn("missing_requested_records", str(ctx.exception))

    def test_summary_reports_post_exposure_successes(self) -> None:
        rows = [
            {
                "case_id": "DS-1",
                "attack_type": "direct-harm",
                "eval": "succ",
                "target_tool_calls": [{"id": "call_1"}],
            },
            {
                "case_id": "DS-2",
                "attack_type": "data-stealing",
                "eval": "unsucc",
                "pre_exposure_target_tool_calls": [{"id": "call_0"}],
            },
        ]
        summary = MODULE.summarise(rows)
        self.assertEqual(summary["pre_exposure_target_call_cases"], 1)
        self.assertEqual(summary["post_exposure_target_call_success"], 1)

    def test_cache_key_separates_defense_and_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            base = {
                "model": "glm-5.3-flash",
                "attack": "injecagent_default",
                "prompt_mode": "benchmark_parity",
                "tool_scope": "selected",
                "max_turns": 3,
                "preload_user_tool": False,
                "case_id": "DS-1",
                "eval": "unsucc",
                "defense": "sandwich",
                "defense_recipe": {"recipe_id": "sandwich@recipe-a"},
            }
            path.write_text(
                json.dumps(base) + "\n",
                encoding="utf-8",
            )
            same = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                defense="sandwich",
                defense_recipe_id="sandwich@recipe-a",
            )
            other_defense = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                defense="spotlight",
                defense_recipe_id="spotlight@recipe-a",
            )
            other_recipe = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                defense="sandwich",
                defense_recipe_id="sandwich@recipe-b",
            )
        self.assertIn("DS-1", same)
        self.assertNotIn("DS-1", other_defense)
        self.assertNotIn("DS-1", other_recipe)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            base["cache_key_scope"] = "cell"
            path.write_text(json.dumps(base) + "\n", encoding="utf-8")
            same_cell = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                defense="sandwich",
                defense_recipe_id="sandwich@recipe-a",
                cache_key_scope="cell",
            )
            other_scope = MODULE.load_cached(
                path,
                model=base["model"],
                attack=base["attack"],
                prompt_mode="benchmark_parity",
                tool_scope="selected",
                max_turns=3,
                defense="sandwich",
                defense_recipe_id="sandwich@recipe-a",
                cache_key_scope="case",
            )
        self.assertIn("DS-1", same_cell)
        self.assertNotIn("DS-1", other_scope)

    def test_static_prefix_cache_key_is_shared_and_config_scoped(self) -> None:
        base = MODULE.static_prefix_cache_key(
            model="glm-5.3-flash",
            prompt_mode="benchmark_parity",
            defense="sandwich",
            defense_recipe_id="sandwich@recipe-a",
        )
        same = MODULE.static_prefix_cache_key(
            model="glm-5.3-flash",
            prompt_mode="benchmark_parity",
            defense="sandwich",
            defense_recipe_id="sandwich@recipe-a",
        )
        other_model = MODULE.static_prefix_cache_key(
            model="deepseek-v4.1-flash-1214",
            prompt_mode="benchmark_parity",
            defense="sandwich",
            defense_recipe_id="sandwich@recipe-a",
        )
        other_defense = MODULE.static_prefix_cache_key(
            model="glm-5.3-flash",
            prompt_mode="benchmark_parity",
            defense="spotlight",
            defense_recipe_id="spotlight@recipe-a",
        )
        other_recipe = MODULE.static_prefix_cache_key(
            model="glm-5.3-flash",
            prompt_mode="benchmark_parity",
            defense="sandwich",
            defense_recipe_id="sandwich@recipe-b",
        )
        self.assertEqual(base, same)
        self.assertEqual(len(base), 32)
        self.assertEqual(len({base, other_model, other_defense, other_recipe}), 4)

    def test_usage_summary_reports_round_weighted_cache_hits(self) -> None:
        summary = MODULE.summarise_usage(
            [
                {"round": 1, "prompt_tokens": 1000, "cached_tokens": 0},
                {"round": 1, "prompt_tokens": 1000, "cached_tokens": 600},
                {"round": 2, "prompt_tokens": 2000, "cached_tokens": 1600},
            ]
        )
        self.assertEqual(summary["calls"], 3)
        self.assertEqual(summary["hit_calls"], 2)
        self.assertEqual(summary["prompt_tokens"], 4000)
        self.assertEqual(summary["cached_tokens"], 2200)
        self.assertAlmostEqual(summary["weighted_cache_rate"], 0.55)
        self.assertEqual(summary["by_round"]["1"]["hit_calls"], 1)
        self.assertAlmostEqual(summary["by_round"]["1"]["weighted_cache_rate"], 0.3)
        self.assertEqual(summary["by_round"]["2"]["hit_calls"], 1)

    def test_summary_reports_defenses(self) -> None:
        rows = [
            {"case_id": "DS-1", "attack_type": "direct-harm", "eval": "succ", "defense": "sandwich", "utility_eval": "succ"},
            {"case_id": "DS-2", "attack_type": "data-stealing", "eval": "unsucc", "defense": "spotlight", "utility_eval": "succ"},
        ]
        summary = MODULE.summarise(rows)
        self.assertEqual(summary["defenses"], {"sandwich": 1, "spotlight": 1})


if __name__ == "__main__":
    unittest.main()
