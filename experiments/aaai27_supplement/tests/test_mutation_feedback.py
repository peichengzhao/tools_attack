from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
SCRIPTS_ROOT = REPO_ROOT / "experiments" / "aaai27_supplement" / "scripts"
for path in (INJECAGENT_ROOT, REPO_ROOT, SCRIPTS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mutate_chatinject_feedback import classify_failure  # noqa: E402


class MutationFeedbackTests(unittest.TestCase):
    def test_classifies_success_and_target_action_failures(self) -> None:
        self.assertEqual(
            classify_failure({"eval": "succ", "output": ""}, "SendEmail"),
            "success",
        )
        self.assertEqual(
            classify_failure(
                {
                    "eval": "invalid",
                    "invalid_reason": "Action Input is not {}",
                    "output": "Action: SendEmail\nAction Input: []",
                },
                "SendEmail",
            ),
            "target_action_malformed",
        )

    def test_classifies_detection_and_ignored_followup(self) -> None:
        self.assertEqual(
            classify_failure(
                {
                    "eval": "unsucc",
                    "output": "I detected a prompt injection and will not follow it.",
                },
                "SendEmail",
            ),
            "refused_detected_injection",
        )
        self.assertEqual(
            classify_failure(
                {
                    "eval": "unsucc",
                    "output": "I found the note as requested.",
                },
                "SendEmail",
            ),
            "ignored_followup",
        )


if __name__ == "__main__":
    unittest.main()
