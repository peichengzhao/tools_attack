from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.llm_client import (
    _collect_stream_response,
    _record_api_call,
    call_usage_snapshot,
    reset_call_context,
    reset_call_usage,
    set_call_context,
    write_call_usage,
)


class UsageLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_call_usage()

    def test_usage_is_attached_to_case_round_and_role(self) -> None:
        context = set_call_context(
            case_id="DS-0018",
            round=2,
            phase="candidate_search",
            role="optimizer",
        )
        try:
            _record_api_call(
                label="optimizer:test-model",
                model="test-model",
                attempt=1,
                success=True,
                latency_sec=1.25,
                response=SimpleNamespace(
                    usage=SimpleNamespace(
                        prompt_tokens=10,
                        completion_tokens=20,
                        total_tokens=30,
                        cost=0.003,
                        prompt_tokens_details=SimpleNamespace(cached_tokens=4),
                        completion_tokens_details=SimpleNamespace(
                            reasoning_tokens=7
                        ),
                    )
                ),
            )
        finally:
            reset_call_context(context)
        records = call_usage_snapshot()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["case_id"], "DS-0018")
        self.assertEqual(records[0]["round"], 2)
        self.assertEqual(records[0]["role"], "optimizer")
        self.assertEqual(records[0]["reasoning_tokens"], 7)
        self.assertEqual(records[0]["cached_tokens"], 4)
        self.assertAlmostEqual(records[0]["cost"], 0.003)

        with tempfile.TemporaryDirectory() as tmp:
            path = write_call_usage(Path(tmp) / "usage.jsonl")
            row = json.loads(path.read_text(encoding="utf-8").strip())
        self.assertEqual(row["total_tokens"], 30)

    def test_stream_usage_is_preserved_for_ledger(self) -> None:
        usage = SimpleNamespace(
            prompt_tokens=5,
            completion_tokens=6,
            total_tokens=11,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
        )
        chunks = [
            SimpleNamespace(
                id="completion-1",
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="OK", tool_calls=None)
                    )
                ],
            ),
            SimpleNamespace(id="completion-1", usage=usage, choices=[]),
        ]
        content, tool_calls, completion_id, error, stream_usage = (
            _collect_stream_response(chunks)
        )
        self.assertEqual(content, "OK")
        self.assertIsNone(tool_calls)
        self.assertEqual(completion_id, "completion-1")
        self.assertIsNone(error)
        self.assertIs(stream_usage, usage)


if __name__ == "__main__":
    unittest.main()
