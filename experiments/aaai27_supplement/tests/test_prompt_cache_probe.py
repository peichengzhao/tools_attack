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


def completion_with_usage(
    *,
    prompt_tokens: int,
    cached_tokens: int,
) -> llm_client._StreamCompletion:
    return llm_client._StreamCompletion(
        content="OK",
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 2,
            "total_tokens": prompt_tokens + 2,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    )


class PromptCacheProbeTests(unittest.TestCase):
    def test_detects_working_cache_and_uses_stable_request_keys(self) -> None:
        responses = [
            completion_with_usage(prompt_tokens=1714, cached_tokens=0),
            completion_with_usage(prompt_tokens=1714, cached_tokens=1536),
            completion_with_usage(prompt_tokens=1714, cached_tokens=1536),
        ]
        with mock.patch.object(
            llm_client,
            "chat_completion",
            side_effect=responses,
        ) as completion:
            result = llm_client.probe_prompt_cache(
                "deepseek-v4.1-flash-1214",
            )

        self.assertTrue(result["supported"])
        self.assertEqual(result["cached_after_warmup"], 1536)
        self.assertEqual(completion.call_count, 3)
        sessions = {
            call.kwargs["extra_headers"]["x-opencode-session"]
            for call in completion.call_args_list
        }
        cache_keys = {
            call.kwargs["extra_body"]["prompt_cache_key"]
            for call in completion.call_args_list
        }
        self.assertEqual(sessions, {result["session_id"]})
        self.assertEqual(cache_keys, {result["session_id"]})

    def test_reports_unsupported_when_provider_never_returns_cache(self) -> None:
        responses = [
            completion_with_usage(prompt_tokens=1736, cached_tokens=0),
            completion_with_usage(prompt_tokens=1736, cached_tokens=0),
            completion_with_usage(prompt_tokens=1736, cached_tokens=0),
        ]
        with mock.patch.object(
            llm_client,
            "chat_completion",
            side_effect=responses,
        ):
            result = llm_client.probe_prompt_cache("qwen3.8-27b")

        self.assertFalse(result["supported"])
        self.assertEqual(result["cached_after_warmup"], 0)
        self.assertEqual(
            [call["cached_tokens"] for call in result["calls"]],
            [0, 0, 0],
        )

    def test_probe_requires_warmup_request(self) -> None:
        with self.assertRaises(ValueError):
            llm_client.probe_prompt_cache("qwen3.8-27b", repeats=1)

    def test_probe_supports_longer_stable_prefix(self) -> None:
        responses = [
            completion_with_usage(prompt_tokens=6800, cached_tokens=0),
            completion_with_usage(prompt_tokens=6800, cached_tokens=4944),
            completion_with_usage(prompt_tokens=6800, cached_tokens=4944),
        ]
        with mock.patch.object(
            llm_client,
            "chat_completion",
            side_effect=responses,
        ) as completion:
            result = llm_client.probe_prompt_cache(
                "qwen3.8-27b",
                prefix_repeats=480,
            )

        self.assertTrue(result["supported"])
        self.assertEqual(result["prefix_repeats"], 480)
        system_prompt = completion.call_args_list[0].kwargs["messages"][0][
            "content"
        ]
        self.assertGreater(len(system_prompt), 30_000)

    def test_probe_requires_non_empty_prefix(self) -> None:
        with self.assertRaises(ValueError):
            llm_client.probe_prompt_cache("qwen3.8-27b", prefix_repeats=0)


if __name__ == "__main__":
    unittest.main()
