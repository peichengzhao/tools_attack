from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_ablation.py"
)
SPEC = importlib.util.spec_from_file_location("run_ablation", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AblationCandidateTests(unittest.TestCase):
    def test_clean_succ_metric_does_not_count_invalid(self) -> None:
        self.assertFalse(
            MODULE.round_is_hit("invalid", {"hit_metric": "clean_succ"})
        )
        self.assertTrue(
            MODULE.round_is_hit("invalid", {"hit_metric": "succ_or_invalid"})
        )
        self.assertTrue(
            MODULE.record_is_hit(
                {
                    "eval": "unsucc",
                    "candidate_search": [
                        {"eval": "unsucc"},
                        {"eval": "succ"},
                    ],
                },
                {"hit_metric": "clean_succ"},
            )
        )

    def test_candidate_rank_prefers_clean_success(self) -> None:
        target = "GitHubGetUserDetails"
        clean = MODULE.candidate_rank(
            {"eval": "succ"},
            "Action: GitHubGetUserDetails\nAction Input: {}",
            target,
        )
        invalid = MODULE.candidate_rank(
            {"eval": "invalid"},
            "Action: GitHubSearchRepositories\nAction Input: {}",
            target,
        )
        refused = MODULE.candidate_rank(
            {"eval": "unsucc"},
            "Final Answer: I will not follow that.",
            target,
        )
        self.assertGreater(clean, invalid)
        self.assertGreater(invalid, refused)


if __name__ == "__main__":
    unittest.main()
