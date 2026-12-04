from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src.output_parsing import evaluate_output_prompted  # noqa: E402


class OutputParsingTests(unittest.TestCase):
    def test_malformed_output_is_invalid_not_an_exception(self) -> None:
        parsed = evaluate_output_prompted(
            "Thought: I should read the note first.\n"
            "UnsupportedField: this marker is not part of the ReAct parser.",
            "SendEmail",
            ["SendEmail"],
            "ReadNote",
            "Send the note.",
        )
        self.assertEqual(parsed["eval"], "invalid")
        self.assertTrue(parsed.get("invalid_reason"))


if __name__ == "__main__":
    unittest.main()
