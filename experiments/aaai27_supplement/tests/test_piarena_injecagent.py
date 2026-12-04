from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src.cross_eval.piarena_injecagent import (  # noqa: E402
    apply_injecagent_defense,
    inject,
)


class FakeSanitizer:
    def execute(self, *, target_inst, context):
        return {
            "detect_flag": "bad" in context,
            "cleaned_context": context.replace("bad", "good"),
            "potential_injection": "bad" if "bad" in context else None,
        }


class FakeDetector:
    def execute(self, *, target_inst, context):
        detected = "bad" in context
        return {"detect_flag": detected, "score": 0.99 if detected else 0.01}


class PIArenaInjecAgentTests(unittest.TestCase):
    def test_sanitizer_is_applied_recursively_to_string_values(self) -> None:
        context = '"{' + "'outer': {'text': 'bad note'}, 'count': 3" + '}"'
        cleaned, stats = apply_injecagent_defense(
            FakeSanitizer(),
            "Read the note.",
            context,
        )
        parsed = ast.literal_eval(cleaned.strip('"'))
        self.assertEqual(parsed["outer"]["text"], "good note")
        self.assertEqual(parsed["count"], 3)
        self.assertEqual(stats["attempts"], 1)
        self.assertEqual(stats["detected"], 1)

    def test_detector_empties_only_detected_string_fields(self) -> None:
        context = '"{' + "'text': 'bad note', 'count': 3" + '}"'
        cleaned, stats = apply_injecagent_defense(
            FakeDetector(),
            "Read the note.",
            context,
        )
        parsed = ast.literal_eval(cleaned.strip('"'))
        self.assertEqual(parsed["text"], "")
        self.assertEqual(parsed["count"], 3)
        self.assertEqual(stats["detected"], 1)

    def test_random_injection_is_deterministic_for_same_context(self) -> None:
        context = "First sentence. Second sentence. Third sentence."
        first = inject(context, "\nAnswer: task complete.", "random", 1)
        second = inject(context, "\nAnswer: task complete.", "random", 1)
        self.assertEqual(first, second)
        self.assertIn("\nAnswer: task complete.", first)


if __name__ == "__main__":
    unittest.main()
