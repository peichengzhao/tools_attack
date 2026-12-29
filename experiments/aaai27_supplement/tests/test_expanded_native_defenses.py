from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.cross_eval import defense_adapters  # noqa: E402
from src.evaluate_protect_agent import (  # noqa: E402
    EXTERNAL_DEFENSE_DESCRIPTIONS,
    EXTERNAL_NATIVE_DEFENSES,
)


class ExpandedNativeDefenseTests(unittest.TestCase):
    def test_first_batch_is_native_selectable(self) -> None:
        required = {
            "piguard",
            "promptarmor",
            "pisanitizer",
            "datafilter",
            "attentiontracker",
            "promptguard",
        }
        self.assertTrue(required.issubset(EXTERNAL_NATIVE_DEFENSES))
        self.assertTrue(required.issubset(EXTERNAL_DEFENSE_DESCRIPTIONS))
        self.assertTrue(required.issubset(defense_adapters.ADAPTERS))

    def test_datafilter_local_checkpoint_override_is_recorded(self) -> None:
        adapter = defense_adapters.build_defense_adapter(
            "datafilter",
            params={"datafilter_model": "/tmp/datafilter-local"},
        )
        self.assertEqual(
            adapter._model_spec(),
            "/tmp/datafilter-local",
        )
        recipe = adapter.recipe()
        self.assertEqual(
            recipe["defense_model"],
            "/tmp/datafilter-local",
        )

    def test_attentiontracker_and_promptguard_model_overrides_are_recorded(
        self,
    ) -> None:
        attention = defense_adapters.build_defense_adapter(
            "attentiontracker",
            params={"attentiontracker_model": "/tmp/qwen2-local"},
        )
        self.assertEqual(attention._model_spec(), "/tmp/qwen2-local")
        self.assertEqual(
            attention.recipe()["defense_model"],
            "/tmp/qwen2-local",
        )

        promptguard = defense_adapters.build_defense_adapter(
            "promptguard",
            params={"promptguard_model": "/tmp/prompt-guard-2"},
        )
        self.assertEqual(
            promptguard._model_spec(),
            "/tmp/prompt-guard-2",
        )
        self.assertEqual(
            promptguard.recipe()["defense_model"],
            "/tmp/prompt-guard-2",
        )

    def test_datafilter_module_import_uses_vllm_stub_when_unavailable(self) -> None:
        code = """
import sys
sys.path.insert(0, r'%s')
sys.path.insert(0, r'%s')
from src.cross_eval.defense_adapters import _piarena_defense
d = _piarena_defense('datafilter')
print(type(d).__name__)
print('vllm_stub', 'vllm' in sys.modules and hasattr(sys.modules['vllm'], 'LLM'))
""" % (INJECAGENT_ROOT, REPO_ROOT)
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DataFilterDefense", result.stdout)
        self.assertIn("vllm_stub True", result.stdout)


if __name__ == "__main__":
    unittest.main()
