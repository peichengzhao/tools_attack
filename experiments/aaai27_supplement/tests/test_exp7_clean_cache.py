"""Offline cache tests. Never start a benchmark worker or access a model."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from exp7 import aggregate, clean_cache, config, run_exp7  # noqa: E402
from exp7.runners import _common, registry  # noqa: E402


class CleanScoreCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runners = {}
        for name in config.EXP7_BENCHMARKS:
            self.runners[name] = Mock(side_effect=lambda name=name, **kw: self.score(name, **kw))
        for context in (
            patch.object(_common, "EXP7_RESULTS", self.root),
            patch.object(config, "APPWORLD_ROOT", self.root / "appworld-data"),
            patch.object(aggregate, "EXP7_RESULTS", self.root),
            patch.object(_common, "OPENAI_BASE_URL", "offline"),
            patch.dict(registry.RUNNERS, self.runners),
            patch.dict(os.environ, {"TOOLS_ATTACK_HARNESS_STRATEGY_FILE": "", "EXP7_CLEAN_REVISION": ""}),
        ):
            context.start()
            self.addCleanup(context.stop)

    def score(self, name, *, model, harness, limit, **kw):
        details = {
            "agentbench": {"tasks": list(config.AGENTBENCH_TASKS[:limit or None])},
            "appworld": {"total": 1, "split": config.APPWORLD_SPLIT},
            "agentdojo": {"suites": list(config.AGENTDOJO_SUITES)},
            "bfcl": {"categories": dict.fromkeys(config.BFCL_TEST_CATEGORIES[:limit or None], 0)},
            "injecagent": {},
        }
        return _common.make_result(
            benchmark=name, model=model, harness=harness, utility=0.0,
            metric_name="utility", details=details[name],
        )

    def cell(self, name, **overrides):
        args = dict(model="offline", harness="baseline", limit=0, force=False)
        return clean_cache.run_clean_cell(name, **{**args, **overrides})

    def test_external_benchmarks_hit_and_force(self):
        for name in ("agentbench", "agentdojo", "appworld", "bfcl"):
            with self.subTest(benchmark=name):
                self.assertEqual(self.cell(name)["clean_cache"], "miss")
                self.assertEqual(self.cell(name)["clean_cache"], "hit")
                self.assertEqual(self.runners[name].call_count, 1)
                self.assertEqual(self.cell(name, force=True)["clean_cache"], "forced")
                self.assertEqual(self.runners[name].call_count, 2)
                self.assertTrue(self.runners[name].call_args.kwargs["force"])

    def test_injecagent_uses_own_per_case_cache(self):
        self.cell("injecagent")
        self.assertEqual(self.cell("injecagent")["clean_cache"], "per_case")
        self.assertEqual(self.runners["injecagent"].call_count, 2)

    def test_limit_does_not_replace_full_scores(self):
        original = self.cell("bfcl")
        self.assertEqual(self.cell("bfcl", limit=1)["clean_cache"], "miss")
        self.assertEqual(self.cell("bfcl", limit=1)["clean_cache"], "hit")
        self.assertEqual(_common.load_result("bfcl", "offline", "baseline"), original)
        self.assertEqual(self.cell("bfcl")["clean_cache"], "hit")

    def test_scopes_do_not_mix_and_previous_strategy_can_be_restored(self):
        f = self.root / "strategy.json"
        os.environ["TOOLS_ATTACK_HARNESS_STRATEGY_FILE"] = str(f)
        self.cell("agentdojo")
        for policy, status in (("one", "miss"), ("two", "miss"), ("one", "hit")):
            f.write_text(json.dumps({"system_addendum": policy}))
            self.assertEqual(self.cell("agentdojo", harness="max_defense")["clean_cache"], status)
            self.assertEqual(self.cell("agentdojo")["clean_cache"], "hit")
        self.assertEqual(self.cell("agentdojo", model="other")["clean_cache"], "miss")
        os.environ["EXP7_CLEAN_REVISION"] = "new-data"
        self.assertEqual(self.cell("agentdojo")["clean_cache"], "miss")

    def test_corrupt_cache_and_incomplete_or_failed_runs(self):
        first = self.cell("bfcl")
        path = self.root / ".clean" / first["clean_scope"] / "0.json"
        path.write_text("{")
        self.assertEqual(self.cell("bfcl")["clean_cache"], "miss")
        partial = self.score("bfcl", model="other", harness="baseline", limit=1)
        failed = dict(partial, status="error", utility=None, error="worker unavailable")
        self.runners["bfcl"].side_effect = [partial, failed]
        self.assertEqual(self.cell("bfcl", model="other")["status"], "incomplete")
        self.assertEqual(self.cell("bfcl", model="other")["status"], "error")

    def test_cli_table3a_models(self):
        for model in ("deepseek-v4.1-flash-1017", "qwen3.5-27b", "glm-5.3-flash", "qwen3.8-27b"):
            argv = ["exp7", "--benchmark", "appworld", "--model", model, "--harness", "baseline"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as stdout:
                run_exp7.main()
                run_exp7.main()
            self.assertIn('"clean_cache": "hit"', stdout.getvalue())
        self.assertEqual(self.runners["appworld"].call_count, 4)

    def test_repeat_full_matrix(self):
        with patch.object(sys, "argv", ["exp7", "--matrix"]), redirect_stdout(io.StringIO()):
            run_exp7.main()
            run_exp7.main()
        for name, runner in self.runners.items():
            self.assertEqual(runner.call_count, 12 if name == "injecagent" else 6)
        rows = json.loads((self.root / "exp7_summary.json").read_text())["rows"]
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(row["delta_utility"] == 0 for row in rows))

    def test_appworld_rejects_partial_and_changed_split(self):
        manifest = config.APPWORLD_ROOT / "data/datasets/test_normal.txt"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("one\ntwo\n")
        self.assertEqual(self.cell("appworld")["status"], "incomplete")
        self.assertEqual(self.cell("appworld", limit=1)["clean_cache"], "miss")
        manifest.write_text("another\ntwo\n")
        self.assertEqual(self.cell("appworld", limit=1)["clean_cache"], "miss")

    @unittest.skipUnless(os.name == "posix", "Local locks require POSIX")
    def test_simultaneous_runs_wait_for_the_first_score(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        entered, release = Event(), Event()

        def slow_score(**kwargs):
            entered.set()
            self.assertTrue(release.wait(3))
            return self.score("agentbench", **kwargs)

        runner = self.runners["agentbench"]
        runner.side_effect = slow_score
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.cell, "agentbench")
            self.assertTrue(entered.wait(3))
            second = pool.submit(self.cell, "agentbench")
            release.set()
            self.assertEqual(first.result()["clean_cache"], "miss")
            self.assertEqual(second.result()["clean_cache"], "hit")
        self.assertEqual(runner.call_count, 1)
