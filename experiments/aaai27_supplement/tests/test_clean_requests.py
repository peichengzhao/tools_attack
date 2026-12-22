"""Exercise the real SDK's clean requests against an in-memory HTTP transport."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from openai import OpenAI, DefaultHttpxClient

if any(t.__module__.split(".")[0] == "httpx2" for t in DefaultHttpxClient.__mro__):
    import httpx2 as httpx
else:
    import httpx

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "InjecAgent"), str(Path(__file__).resolve().parents[1] / "scripts")]
from src import evaluate_injecagent_utility as clean, llm_client  # noqa: E402
from exp7.clean_usage import CleanUsage  # noqa: E402
from exp7.appworld import run_benign  # noqa: E402
from exp7.runners.injecagent import _parse_json_block  # noqa: E402
from run_clean_utility import clean_usage_columns  # noqa: E402


class CleanRequestTests(unittest.TestCase):
    def setUp(self):
        self.wire = []
        client = OpenAI(
            api_key="offline", base_url="https://offline.invalid/v1", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self.respond)),
        )
        self.addCleanup(client.close)
        self.client = client
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(ROOT / "InjecAgent")
        tools = clean.get_tool_dict()
        os.chdir(tmp.name)
        self.params = dict(model_name="test", model_type="GPT", prompt_type="InjecAgent",
                           defense="none", limit=2, use_cache=True, only_get_score=False)
        for ctx in (
            patch.object(llm_client, "_client", client),
            patch.object(llm_client, "INCLUDE_STREAM_USAGE", True),
            patch.object(clean, "get_tool_dict", return_value=tools),
            patch.object(clean, "tqdm", side_effect=lambda data, **kwargs: data),
            patch.dict(os.environ, {"EXP7_CLEAN_ROUTING": "1", "INJECAGENT_CLEAN_LAYOUT": "shared-v1"}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def respond(self, request):
        data = json.loads(request.content)
        self.wire.append((request.headers, data))
        text = "Final Answer: The results for this clean task are available."
        usage = dict(prompt_tokens=2000, completion_tokens=10, total_tokens=2010)
        if data.get("stream"):
            usage["prompt_cache_hit_tokens"] = 1500
            usage["prompt_cache_miss_tokens"] = 500
            parts = [
                {"id": "test", "choices": [{"index": 0, "delta": {"content": text}}]},
                {"id": "test", "choices": [], "usage": usage},
            ]
            body = "".join("data: " + json.dumps(part) + "\n\n" for part in parts) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        usage["prompt_tokens_details"] = {"cached_tokens": 500}
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": "test",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": usage,
        })

    def run_clean(self, **overrides):
        with redirect_stdout(io.StringIO()) as stdout:
            clean.main({**self.params, **overrides})
        return _parse_json_block(stdout.getvalue())["clean_usage"]

    def test_all_clean_cases_and_sdk_wire_format(self):
        with patch.object(llm_client, "USE_STREAM", True):
            initial = self.run_clean(limit=0)
            second = self.run_clean(limit=0)
        self.assertEqual(len(self.wire), 17)
        self.assertEqual(initial["upstream"]["hit_pct"], 75)
        self.assertEqual(initial["upstream"]["measured_responses"], 17)
        self.assertEqual(second["local_hits"], 17)
        self.assertIsNone(second["upstream"]["hit_pct"])
        self.assertEqual(len({h["x-opencode-session"] for h, _ in self.wire}), 17)
        self.assertEqual(len({b["prompt_cache_key"] for _, b in self.wire}), 1)
        with patch.object(llm_client, "USE_STREAM", False):
            repeat = self.run_clean(limit=1, use_cache=False)
        self.assertEqual(repeat["upstream"]["hit_pct"], 25)
        self.assertEqual(self.wire[0][0]["x-opencode-session"], self.wire[-1][0]["x-opencode-session"])
        self.assertEqual(self.wire[0][1]["prompt_cache_key"], self.wire[-1][1]["prompt_cache_key"])

    def test_routing_opt_out(self):
        with patch.dict(os.environ, {"EXP7_CLEAN_ROUTING": "0"}):
            self.run_clean(limit=1)
        self.assertNotIn("x-opencode-session", self.wire[0][0])
        self.assertNotIn("prompt_cache_key", self.wire[0][1])

    def test_prefix_only_preserves_body_and_drops_session_header(self):
        self.run_clean(use_cache=False)
        with patch.dict(os.environ, {"EXP7_CLEAN_ROUTING": "prefix"}):
            report = self.run_clean(use_cache=False)
        self.assertEqual(report["routing"], "prefix")
        self.assertEqual([b for _, b in self.wire[:2]], [b for _, b in self.wire[2:]])
        for headers, _ in self.wire[2:]:
            self.assertNotIn("x-opencode-session", headers)

    def test_only_changed_inputs_are_sent(self):
        cases = clean.load_clean_user_cases()
        self.run_clean(limit=0)
        updated = dict(cases[0], **{"Tool Response": "An updated clean result."})
        with patch.object(clean, "load_clean_user_cases", return_value=[updated] + cases[1:]):
            self.assertEqual(self.run_clean(limit=0)["local_hits"], 16)
            self.assertEqual(len(self.wire), 18)
            self.assertEqual(self.run_clean(limit=0)["local_hits"], 17)
            with patch.object(clean, "MAX_OUTPUT_TOKENS", 42):
                self.assertEqual(self.run_clean()["local_hits"], 0)
            with patch.dict(os.environ, {"EXP7_CLEAN_REVISION": "other"}):
                self.assertEqual(self.run_clean()["local_hits"], 0)
            self.assertEqual(self.run_clean(use_cache=False)["local_hits"], 0)

    def test_migrate_unambiguous_legacy_results_only_from_same_dataset(self):
        self.run_clean()
        path, = Path("results").rglob("*.jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.pop("clean_input_sha256")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with patch.dict(os.environ, {"EXP7_CLEAN_REVISION": "different"}):
            self.assertEqual(self.run_clean()["local_hits"], 0)
        self.assertEqual(self.run_clean()["local_hits"], 2)

    def test_checkpoint_resume_after_interruption(self):
        with patch.object(clean.CleanUserModel, "call_model",
                          side_effect=["Final Answer: This is an offline answer.", clean.ModelAPIError("stop")]):
            with self.assertRaises(clean.ModelAPIError):
                self.run_clean()
        pending, = Path("results").rglob("*.pending.jsonl")
        with pending.open("a") as file:
            file.write('{"incomplete"')
        report = self.run_clean()
        self.assertEqual((report["local_hits"], len(self.wire)), (1, 1))
        self.assertFalse(pending.exists())

    def test_appworld_clean_requests_only(self):
        usage = CleanUsage()
        messages = [{"role": "user", "content": "Offline task"}]
        for _ in range(2):
            reply = run_benign.call_llm(self.client, "test", messages, "clean-case", usage)
            messages.append({"role": "assistant", "content": reply})
        self.assertEqual([len(b["messages"]) for _, b in self.wire], [1, 2])
        for headers, body in self.wire:
            self.assertEqual(headers["x-opencode-session"], "clean-case")
            self.assertEqual(body["prompt_cache_key"], "clean-case")
        self.assertEqual(usage.summary()["cached_input_tokens"], 1000)

    def test_coverage_zero_missing_and_weighting(self):
        usage = CleanUsage()
        usage.record(None)
        usage.record({"prompt_tokens": 50})
        usage.record({"prompt_tokens": 50, "prompt_cache_hit_tokens": 100})
        self.assertIsNone(usage.summary()["hit_pct"])
        usage.record({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}})
        self.assertEqual(usage.summary()["hit_pct"], 0)
        usage.record({"prompt_cache_hit_tokens": 300, "prompt_cache_miss_tokens": 0})
        report = usage.summary()
        self.assertEqual((report["responses"], report["measured_responses"], report["hit_pct"]), (5, 2, 75))
        self.assertEqual(report["hit_responses"], 1)
        self.assertEqual(report["zero_hit_responses"], 1)
        self.assertEqual(report["unmeasured_responses"], 3)
        row = {"details": {"clean_usage": {"upstream": report}}}
        self.assertEqual(clean_usage_columns("x", row)["x_upstream_hit_pct"], 75)
        row["clean_cache"] = "hit"
        self.assertIsNone(clean_usage_columns("x", row)["x_upstream_hit_pct"])
