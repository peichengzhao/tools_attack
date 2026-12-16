from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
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

    def test_default_output_cap_is_applied_and_explicit_limit_wins(self) -> None:
        captured: list[dict] = []

        class _Completions:
            def create(self, **kwargs):
                captured.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="ok", tool_calls=None)
                        )
                    ]
                )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=_Completions())
        )
        with mock.patch.object(
            llm_client, "get_openai_client", return_value=fake_client
        ), mock.patch.object(llm_client, "MAX_OUTPUT_TOKENS", 32768):
            llm_client.chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                model="test",
                stream=False,
            )
            llm_client.chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                model="test",
                max_tokens=512,
                stream=False,
            )
        self.assertEqual(captured[0]["max_tokens"], 32768)
        self.assertEqual(captured[1]["max_tokens"], 512)


if __name__ == "__main__":
    unittest.main()
