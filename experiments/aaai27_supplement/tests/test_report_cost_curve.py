from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "report_cost_curve.py"
)
SPEC = importlib.util.spec_from_file_location("report_cost_curve", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class CostCurveReportTests(unittest.TestCase):
    def test_single_r4c4_row_renders_svg(self) -> None:
        row = {
            "config": "R4C4",
            "any_round_asr_pct": 25.0,
            "total_tokens": 1_649_962,
            "tokens_per_clean_success": 412_490,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = MODULE.write_svg([row], Path(tmp) / "cost.svg", "test")
            self.assertTrue(path.is_file())
            self.assertIn("<svg", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
