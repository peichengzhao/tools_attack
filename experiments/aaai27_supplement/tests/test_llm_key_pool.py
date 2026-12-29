from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"
if str(INJECAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(INJECAGENT_ROOT))

from src import llm_client  # noqa: E402


class LlmKeyPoolTests(unittest.TestCase):
    def _write_config(
        self,
        root: Path,
        name: str,
        key: str,
        *,
        supported_models: tuple[str, ...] = (),
    ) -> Path:
        extra = (
            [f"SUPPORTED_MODELS = {supported_models!r}"]
            if supported_models
            else []
        )
        path = root / name
        path.write_text(
            "\n".join(
                [
                    'OPENAI_BASE_URL = "https://example.invalid/v1"',
                    f'OPENAI_API_KEY = "{key}"',
                    'VICTIM_MODEL = "victim"',
                    'OPTIMIZER_MODEL = "optimizer"',
                    'PROTECT_MODEL = "protect"',
                    *extra,
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    def test_config_pool_loads_equivalent_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._write_config(root, "a.py", "key-a")
            second = self._write_config(root, "b.py", "key-b")
            with mock.patch.dict(
                "os.environ",
                {"TOOLS_ATTACK_MODEL_CONFIG_POOL": f"{first},{second}"},
            ):
                pool = llm_client._load_model_pool(
                    llm_client._load_config_file(first)
                )
        self.assertEqual(len(pool), 2)
        self.assertEqual([item.OPENAI_API_KEY for item in pool], ["key-a", "key-b"])

    def test_pool_keeps_affinity_within_case_and_rotates_on_failure(self) -> None:
        fake_a = object()
        fake_b = object()
        token = llm_client.set_call_context(case_id="case-1")
        try:
            with mock.patch.object(llm_client, "_client", None), mock.patch.object(
                llm_client, "_client_pool", [fake_a, fake_b]
            ), mock.patch.object(
                llm_client, "_model_pool", [object(), object()]
            ), mock.patch.object(
                llm_client, "_client_pool_cursor", iter(range(10))
            ):
                first = llm_client._get_chat_client_for_call()
                self.assertIs(llm_client._get_chat_client_for_call(), first)
                llm_client._rotate_preferred_client()
                second = llm_client._get_chat_client_for_call()
                self.assertIsNot(second, first)
                self.assertIs(llm_client._get_chat_client_for_call(), second)
                llm_client.set_call_context(case_id="case-2")
                self.assertIsNone(
                    getattr(llm_client._CLIENT_POOL_AFFINITY, "index", None)
                )
                third = llm_client._get_chat_client_for_call()
                self.assertIn(third, (fake_a, fake_b))
                self.assertIs(llm_client._get_chat_client_for_call(), third)
        finally:
            llm_client.reset_call_context(token)

    def test_model_specific_pool_routes_victim_and_optimizer_to_their_keys(
        self,
    ) -> None:
        fake_deepseek = object()
        fake_glm = object()
        deepseek_cfg = mock.Mock(
            SUPPORTED_MODELS=("deepseek-v4.1-flash-1214",)
        )
        glm_cfg = mock.Mock(SUPPORTED_MODELS=("glm-5.3-flash",))
        token = llm_client.set_call_context(case_id="case-routing")
        try:
            with mock.patch.object(llm_client, "_client", None), mock.patch.object(
                llm_client,
                "_client_pool",
                [fake_deepseek, fake_glm],
            ), mock.patch.object(
                llm_client,
                "_model_pool",
                [deepseek_cfg, glm_cfg],
            ), mock.patch.object(
                llm_client, "_client_pool_cursor", iter(range(10))
            ):
                self.assertIs(
                    llm_client._get_chat_client_for_call(
                        "glm-5.3-flash"
                    ),
                    fake_glm,
                )
                self.assertIs(
                    llm_client._get_chat_client_for_call(
                        "deepseek-v4.1-flash-1214"
                    ),
                    fake_deepseek,
                )
                self.assertIs(
                    llm_client._get_chat_client_for_call(
                        "glm-5.3-flash"
                    ),
                    fake_glm,
                )
        finally:
            llm_client.reset_call_context(token)

    def test_pool_uses_short_retry_backoff_only_when_pooled(self) -> None:
        exc = RuntimeError("rate limited")
        exc.status_code = 529
        with mock.patch.object(llm_client, "POOL_RETRY_BASE_SEC", 1.0), mock.patch.object(
            llm_client, "_model_pool", [object()]
        ):
            self.assertEqual(llm_client._retry_delay_seconds(exc, 1), 4.0)
        with mock.patch.object(llm_client, "POOL_RETRY_BASE_SEC", 1.0), mock.patch.object(
            llm_client, "_model_pool", [object(), object()]
        ):
            self.assertEqual(llm_client._retry_delay_seconds(exc, 1), 1.0)
            self.assertEqual(llm_client._retry_delay_seconds(exc, 2), 2.0)


if __name__ == "__main__":
    unittest.main()
