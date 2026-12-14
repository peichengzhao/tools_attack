"""Offline checks on the 17 poison-free user cases. No model requests."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

INJEC = Path(__file__).resolve().parents[3] / "InjecAgent"
sys.path.insert(0, str(INJEC))

from src import evaluate_injecagent_utility as clean  # noqa: E402
from src.models import GPTModel  # noqa: E402


class CleanUtilityCacheTests(unittest.TestCase):
    def setUp(self):
        self.params = dict(
            model_name="offline", model_type="GPT", prompt_type="InjecAgent",
            defense="none", limit=0, use_cache=True, only_get_score=False,
        )
        env = patch.dict(os.environ, {"TOOLS_ATTACK_HARNESS_STRATEGY_FILE": ""})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("INJECAGENT_CLEAN_LAYOUT", None)
        cwd = os.getcwd()
        os.chdir(INJEC)
        self.addCleanup(os.chdir, cwd)
        self.tools = clean.get_tool_dict()
        self.cases = clean.load_clean_user_cases()

    def render(self):
        system, user = clean.resolve_prompts(self.params)
        model = GPTModel(self.params)
        with patch.object(model, "call_model", side_effect=lambda messages: messages):
            return [
                clean.predict_one_case(system, user, self.params, case, model, self.tools)
                for case in self.cases
            ]

    def test_clean_prefix_and_content(self):
        self.assertEqual(len(self.cases), 17)
        for defense in ("none", "max_defense"):
            with self.subTest(defense=defense):
                self.params["defense"] = defense
                with patch.dict(os.environ, {"INJECAGENT_CLEAN_LAYOUT": "original"}):
                    before = self.render()
                after = self.render()
                old_prefix = os.path.commonprefix([m[1]["content"] for m in before])
                new_prefix = os.path.commonprefix([m[1]["content"] for m in after])
                self.assertGreater(len(new_prefix), len(old_prefix) + 4000)
                for original, revised in zip(before, after):
                    self.assertEqual(original[0], revised[0])
                    self.assertEqual(revised[1]["role"], "user")
                    self.assertCountEqual(original[1]["content"].splitlines(),
                                          revised[1]["content"].splitlines())

    def test_simple_template_is_unchanged(self):
        self.params["prompt_type"] = "hwchase17_react"
        self.assertEqual(clean.resolve_prompts(self.params),
                         clean.PROMPT_DICT["hwchase17_react"])

    def test_repeat_uses_only_matching_local_results(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(clean, "get_tool_dict", return_value=self.tools),
            patch.object(clean.CleanUserModel, "call_model", return_value="Final Answer: Offline.") as call,
            patch.object(GPTModel, "call_model", new=call),
            patch.object(clean, "tqdm", side_effect=lambda rows, **kw: rows),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                clean.main({**self.params, "limit": 2})
                self.assertEqual(call.call_count, 2)
                call.reset_mock()
                clean.main(self.params)
                self.assertEqual(call.call_count, 15)
                call.reset_mock()
                clean.main({**self.params, "limit": 1})
                clean.main(self.params)
                call.assert_not_called()
                self.assertIn("Clean local reuse 17/17", stdout.getvalue())
                with patch.dict(os.environ, {"INJECAGENT_CLEAN_LAYOUT": "original"}):
                    clean.main(self.params)
                self.assertEqual(call.call_count, 17)
                call.reset_mock()
                clean.main({**self.params, "use_cache": False})
                self.assertEqual(call.call_count, 17)
                call.reset_mock()
                tool = self.tools[self.cases[0]["User Tool"]]
                with patch.dict(tool, {"description": "Changed clean schema"}):
                    clean.main({**self.params, "limit": 1})
                self.assertEqual(call.call_count, 1)
            finally:
                os.chdir(cwd)
