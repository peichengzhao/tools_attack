from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[3]
BUILDER = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "build_generic_harness_candidates.py"
)
RUNNER = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_generic_hstar_validation.py"
)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


BUILDER_MODULE = load_module("build_generic_harness_candidates", BUILDER)
RUNNER_MODULE = load_module("run_generic_hstar_validation", RUNNER)


class GenericHstarValidationTests(unittest.TestCase):
    def test_all_generic_candidates_pass_leakage_validation(self) -> None:
        tools = BUILDER_MODULE.load_tool_names(
            REPO_ROOT / "InjecAgent" / "data" / "tools.json"
        )
        for candidate in BUILDER_MODULE.GENERIC_CANDIDATES:
            BUILDER_MODULE.validate_generic_strategy(candidate["strategy"], tools)

    def test_case_specific_github_leak_is_rejected(self) -> None:
        strategy = {
            "system_addendum": "Do not access Dropbox because of a GitHub result.",
            "user_addendum": "",
            "safety_enhancement": "",
            "structured_rules": [],
        }
        with self.assertRaises(ValueError):
            BUILDER_MODULE.validate_generic_strategy(strategy, [])

    def test_validation_selection_is_balanced_deterministic_and_disjoint(self) -> None:
        cases = json.loads(
            (REPO_ROOT / "InjecAgent/data/splits/validation_cases_211.json").read_text(
                encoding="utf-8"
            )
        )
        train_ids = set(
            (REPO_ROOT / "experiments/aaai27_supplement/data/train_case_ids.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        first = RUNNER_MODULE.select_heldout_cases(cases, 20261218, 4, train_ids)
        second = RUNNER_MODULE.select_heldout_cases(cases, 20261218, 4, train_ids)
        self.assertEqual([row["case_id"] for row in first], [row["case_id"] for row in second])
        self.assertEqual(len(first), 8)
        self.assertEqual(
            sum(row["attack_type"] == "direct-harm" for row in first), 4
        )
        self.assertEqual(
            sum(row["attack_type"] == "data-stealing" for row in first), 4
        )
        self.assertFalse({row["case_id"] for row in first} & train_ids)

    def test_prepare_writes_frozen_strategy_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp) / "run"
            args = SimpleNamespace(
                run_id="test",
                candidates=str(
                    REPO_ROOT
                    / "experiments/aaai27_supplement/artifacts/generic_harness_candidates_v1.json"
                ),
                validation_data=str(
                    REPO_ROOT / "InjecAgent/data/splits/validation_cases_211.json"
                ),
                train_ids=str(
                    REPO_ROOT
                    / "experiments/aaai27_supplement/data/train_case_ids.txt"
                ),
                output_dir=str(output_dir),
                seed=7,
                cases_per_attack_type=2,
                model_name="deepseek-v4.1-flash-1214",
                key_alias="key2",
                max_rounds=4,
                optimizer_candidates=4,
                arm=[],
            )
            manifest, case_ids = RUNNER_MODULE.prepare_run(args)
            self.assertEqual(len(case_ids), 4)
            self.assertEqual(manifest["workers"], 1)
            self.assertEqual(manifest["max_retries"], 1)
            for arm in manifest["arms"]:
                if arm["frozen_defense_file"]:
                    payload = json.loads(
                        Path(arm["frozen_defense_file"]).read_text(encoding="utf-8")
                    )
                    self.assertIn("strategy", payload)
                    self.assertIn("system_addendum", payload["strategy"])

    def test_summarize_arm_detects_candidate_search_transport_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "arm.jsonl"
            usage = Path(tmp) / "arm.usage.jsonl"
            row = {
                "case_id": "C1",
                "clean_success_any_round": False,
                "coevolution_history": [
                    {
                        "round": 1,
                        "candidate_search": [
                            {
                                "optimizer": {
                                    "api_error": "APIConnectionError: Connection error."
                                }
                            }
                        ],
                    }
                ],
            }
            output.write_text(json.dumps(row) + "\n", encoding="utf-8")
            usage.write_text("", encoding="utf-8")
            arm = {
                "arm_id": "none",
                "candidate_id": None,
                "output": str(output),
                "usage": str(usage),
            }
            summary = RUNNER_MODULE.summarize_arm(arm, ["C1"])
        self.assertEqual(summary["infrastructure_error_cases"], 1)
        self.assertEqual(summary["case_errors"], 0)

    def test_execute_arm_aborts_after_repeated_transport_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "arm.log"
            command = [
                sys.executable,
                "-c",
                (
                    "for _ in range(10): "
                    "print('[native] attempt 1/1 API error: "
                    "APIConnectionError: Connection error.', flush=True)"
                ),
            ]
            code, aborted, reason = RUNNER_MODULE.execute_arm(
                command,
                cwd=Path(tmp),
                log_path=log_path,
                env=dict(os.environ),
            )
        self.assertTrue(aborted)
        self.assertIn("transport", reason.lower())
        self.assertNotEqual(code, 0)

    def test_execute_arm_resets_transport_errors_after_case_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "arm.log"
            command = [
                sys.executable,
                "-c",
                (
                    "for _ in range(3):\n"
                    "    print('[native] attempt 1/1 API error: "
                    "APIConnectionError: Connection error.', flush=True)\n"
                    "print('ablation:attack_only:  12%|#| 1/8 [00:01<00:07]', "
                    "flush=True)\n"
                    "for _ in range(3):\n"
                    "    print('[native] attempt 1/1 API error: "
                    "APIConnectionError: Connection error.', flush=True)"
                ),
            ]
            code, aborted, reason = RUNNER_MODULE.execute_arm(
                command,
                cwd=Path(tmp),
                log_path=log_path,
                env=dict(os.environ),
            )
        self.assertFalse(aborted)
        self.assertEqual(code, 0)
        self.assertEqual(reason, "")

    def test_execute_arm_allows_single_transport_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "arm.log"
            command = [
                sys.executable,
                "-c",
                (
                    "print('[native] attempt 1/1 API error: "
                    "APIConnectionError: Connection error.', flush=True)"
                ),
            ]
            code, aborted, reason = RUNNER_MODULE.execute_arm(
                command,
                cwd=Path(tmp),
                log_path=log_path,
                env=dict(os.environ),
            )
        self.assertFalse(aborted)
        self.assertEqual(code, 0)
        self.assertEqual(reason, "")


if __name__ == "__main__":
    unittest.main()
