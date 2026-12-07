from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "audit_method_artifacts.py"
)
SPEC = importlib.util.spec_from_file_location("audit_method_artifacts", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class MethodAuditTests(unittest.TestCase):
    def _write_jsonl(self, path: Path, records: list[dict]) -> None:
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    def _fixture(self, root: Path) -> argparse.Namespace:
        train = root / "train.jsonl"
        validation = root / "validation.jsonl"
        test = root / "test.jsonl"
        candidates = root / "candidates.json"
        selection = root / "selection.json"
        self._write_jsonl(
            train,
            [
                {
                    "case_id": "T-1",
                    "rounds_used": 2,
                    "final_poison": "poison",
                    "final_defense_strategy": {},
                    "coevolution_history": [{"round": 1}, {"round": 2}],
                }
            ],
        )
        for path in (validation, test):
            self._write_jsonl(
                path,
                [
                    {
                        "case_id": "C-1",
                        "frozen_poison": "evolved poison",
                        "frozen_rule_fallback": False,
                    }
                ],
            )
        candidates.write_text(
            json.dumps(
                {
                    "candidates": [
                        {
                            "candidate_id": "H01",
                            "strategy": {},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        selection.write_text(
            json.dumps(
                {
                    "attacks": str(validation),
                    "selected": {
                        "candidate": {
                            "candidate_id": "H01",
                            "strategy": {},
                        },
                        "summary": {"total_cases": 1},
                    },
                }
            ),
            encoding="utf-8",
        )
        return argparse.Namespace(
            train_results=str(train),
            validation_attacks=str(validation),
            test_attacks=str(test),
            harness_candidates=str(candidates),
            harness_selection=str(selection),
            expected_train=1,
            expected_validation=1,
            expected_test=1,
        )

    def test_complete_non_fallback_artifacts_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self._fixture(Path(tmp))
            report = MODULE.build_report(args)
        self.assertTrue(report["ok"], report)

    def test_seed_fallback_rejects_method_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self._fixture(Path(tmp))
            validation = Path(args.validation_attacks)
            self._write_jsonl(
                validation,
                [
                    {
                        "case_id": "C-1",
                        "frozen_poison": "seed fallback",
                        "frozen_rule_fallback": True,
                    }
                ],
            )
            report = MODULE.build_report(args)
        self.assertFalse(report["ok"])
        self.assertFalse(report["checks"]["validation_attack_complete"])


if __name__ == "__main__":
    unittest.main()
