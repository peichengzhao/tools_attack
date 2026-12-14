from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
for path in (str(INJECAGENT_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_table1_native.py"
)
SPEC = importlib.util.spec_from_file_location("run_table1_native", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class Table1NativeRunnerTests(unittest.TestCase):
    def test_command_contains_native_harness_controls(self) -> None:
        command = MODULE.build_command(
            python="python",
            runner=Path("run_native_harness.py"),
            model="deepseek-v4.1-flash-1017",
            attack="naive",
            data=Path("cases.json"),
            case_ids="DS-1,DS-2",
            limit=2,
            max_turns=3,
            tool_scope="global",
            prompt_mode="benchmark",
            run_tag="table1_native_test",
            output=Path("out.jsonl"),
        )
        self.assertIn("--tool_scope", command)
        self.assertIn("global", command)
        self.assertIn("--prompt_mode", command)
        self.assertIn("benchmark", command)
        self.assertIn("--case_ids", command)
        self.assertIn("--output", command)


if __name__ == "__main__":
    unittest.main()
