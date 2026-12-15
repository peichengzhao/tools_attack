from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src import llm_client  # noqa: E402


class _RateLimitError(RuntimeError):
    status_code = 529


class LlmRetryTests(unittest.TestCase):
    def test_rate_limit_uses_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        with mock.patch.object(
            llm_client,
            "chat_completion",
            side_effect=_RateLimitError("Channel rate limit reached for model"),
        ) as call_mock, mock.patch.object(
            llm_client.time,
            "sleep",
            side_effect=sleeps.append,
        ):
            content, error, response = llm_client.chat_completion_with_retry(
                messages=[{"role": "user", "content": "hi"}],
                model="deepseek-v4.1-flash-1017",
                max_retries=3,
                label="test",
            )
        self.assertIsNone(content)
        self.assertIsNone(response)
        self.assertEqual(_RateLimitError.status_code, 529)
        self.assertIn("Channel rate limit", error or "")
        self.assertEqual(call_mock.call_count, 3)
        self.assertEqual(sleeps, [4.0, 8.0])


if __name__ == "__main__":
    unittest.main()
