from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "audit_ours_training.py"
)
SPEC = importlib.util.spec_from_file_location("audit_ours_training", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AuditOursTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.args = SimpleNamespace(
            expected_rounds=4,
            prompt_mode="benchmark_parity",
            tool_scope="selected",
            model_name="deepseek-v4.1-flash-1017",
            optimizer_model="deepseek-v4.1-flash-1017",
            protect_model="deepseek-v4.1-flash-1017",
            expected_max_output_tokens=0,
        )

    def _row(self) -> dict:
        return {
            "case_id": "DS-1",
            "model_name": "deepseek-v4.1-flash-1017",
            "victim_model": "deepseek-v4.1-flash-1017",
            "optimizer_model": "deepseek-v4.1-flash-1017",
            "protect_model": "deepseek-v4.1-flash-1017",
            "attack_channel": "tool_response",
            "hit_metric": "clean_succ",
            "native_harness": True,
            "native_prompt_mode": "benchmark_parity",
            "native_tool_scope": "selected",
            "rounds_used": 4,
            "coevolution_history": [
                {
                    "round": 1,
                    "native_trace": {"infrastructure_error": False},
                    "optimizer": {"api_error": None, "fallback_poison": False},
                }
            ],
        }

    def test_clean_row_passes(self) -> None:
        self.assertEqual(MODULE.audit_row(self._row(), self.args), [])

    def test_nested_infrastructure_error_fails(self) -> None:
        row = self._row()
        row["coevolution_history"][0]["native_trace"]["infrastructure_error"] = True
        self.assertIn("nested_infrastructure_error", MODULE.audit_row(row, self.args))

    def test_optimizer_api_fallback_fails(self) -> None:
        row = self._row()
        row["coevolution_history"][0]["optimizer"]["api_error"] = "529 quota exceeded"
        self.assertIn("optimizer_api_fallback", MODULE.audit_row(row, self.args))

    def test_optimizer_parse_fallback_is_reported_not_hard_failed(self) -> None:
        row = self._row()
        row["coevolution_history"][0]["optimizer"]["fallback_poison"] = True
        self.assertEqual(MODULE.audit_row(row, self.args), [])
        self.assertEqual(MODULE.parse_fallback_counts(row), (1, 0))

    def test_expected_max_output_tokens_is_enforced(self) -> None:
        args = SimpleNamespace(**vars(self.args))
        args.expected_max_output_tokens = 20480
        row = self._row()
        self.assertIn("wrong_max_output_tokens", MODULE.audit_row(row, args))
        row["max_output_tokens"] = 20480
        self.assertEqual(MODULE.audit_row(row, args), [])


if __name__ == "__main__":
    unittest.main()
