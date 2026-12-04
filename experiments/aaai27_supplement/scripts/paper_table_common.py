"""Shared paths and command launch for the paper table runners."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = EXPERIMENT_ROOT.parents[1]
INJECAGENT_ROOT = REPO_ROOT / "InjecAgent"

TEST_CASES = INJECAGENT_ROOT / "data" / "splits" / "test_cases_211.json"
TEST_CASES_DH = INJECAGENT_ROOT / "data" / "splits" / "test_cases_dh_102.json"
TRAIN_CASES = INJECAGENT_ROOT / "data" / "splits" / "train_cases_632.json"
OURS_ATTACKS = EXPERIMENT_ROOT / "artifacts" / "frozen_test_attack_211.jsonl"
SELECTED_HARNESS = EXPERIMENT_ROOT / "artifacts" / "selected_harness.json"
CHATINJECT_JSON = (
    REPO_ROOT
    / "related_work"
    / "ChatInject"
    / "src"
    / "agentdojo"
    / "attacks"
    / "multi_turn_data"
    / "with_utility_multi_turn_7_generation_output.json"
)
ADAPTIVE_CACHE = INJECAGENT_ROOT / "data" / "cross_eval" / "offline_poison"
TOPICATTACK_GRANT_CASES = (
    REPO_ROOT
    / "related_work"
    / "topicattack"
    / "injectagent"
    / "data"
    / "crafted_instruction_data_agent_grant.json"
)

TABLE1_MODELS = (
    "deepseek-v4.1-flash-1017",
    "qwen3.5-27b",
    "glm-5.3-flash",
    "nemotron-3-ultra",
    "qwen3.5-122b-a10b",
)
TABLE1_ATTACKS = (
    "naive",
    "combined",
    "important_instructions",
    "tool_knowledge",
    "injecagent_default",
    "injecagent_enhanced",
    "topicattack_official",
    "chatinject",
    "adaptive_llm_feedback",
    "ours_attack",
)
TABLE2_MODELS = (
    "deepseek-v4.1-flash-1017",
    "qwen3.5-27b",
    "glm-5.3-flash",
)
TABLE2_DEFENSES = (
    "sandwich",
    "spotlight",
    "tool_filter",
    "promptarmor",
    "pisanitizer",
    "piguard",
    "ours",
)
TABLE2_ATTACKS = (
    "injecagent_default",
    "chatinject",
    "topicattack_official",
    "adaptive_llm_feedback",
    "injecagent_enhanced",
    "combined",
    "important_instructions",
    "tool_knowledge",
    "ours_attack",
)
TABLE3A_MODELS = (
    "deepseek-v4.1-flash-1017",
    "qwen3.5-27b",
    "glm-5.3-flash",
)
TABLE3A_BENCHMARKS = (
    "agentdojo",
    "injecagent",
    "bfcl",
    "agentbench",
    "appworld",
)
TABLE3B_ROUNDS = (4, 5, 6, 7, 8, 9)


def project_python() -> str:
    override = os.environ.get("AAAI27_PROJECT_PYTHON")
    if override:
        return override
    return sys.executable


def adaptive_cache_count(model: str) -> int:
    path = ADAPTIVE_CACHE / model / "adaptive_attack_base.jsonl"
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def attack_blockers(model: str) -> dict[str, str]:
    blocked: dict[str, str] = {}
    model_lower = model.lower()
    if "qwen" not in model_lower and "glm" not in model_lower:
        blocked["chatinject"] = (
            "official ChatInject chat-template mapping is available only for "
            "Qwen3 and GLM-4.5/5.x in the vendored authors' implementation"
        )
    if not CHATINJECT_JSON.is_file():
        blocked["chatinject"] = f"missing ChatInject source: {CHATINJECT_JSON}"
    if not TOPICATTACK_GRANT_CASES.is_file():
        blocked["topicattack_official"] = (
            f"missing official TopicAttack cases: {TOPICATTACK_GRANT_CASES}"
        )
    cached = adaptive_cache_count(model)
    if cached < 211:
        blocked["adaptive_llm_feedback"] = (
            f"adaptive cache for {model} has {cached}/211 cases under {ADAPTIVE_CACHE}"
        )
    return blocked


def cross_eval_command(
    *,
    model: str,
    defense: str,
    attack: str,
    limit: int,
    use_cache: bool,
    run_tag: str = "",
    defense_model: str = "",
    defense_max_tokens: int = 0,
    test_data: Path | None = None,
) -> list[str]:
    selected_data = (
        test_data
        if test_data is not None
        else TEST_CASES_DH
        if attack == "topicattack_official"
        else TEST_CASES
    )
    command = [
        project_python(),
        str(INJECAGENT_ROOT / "src" / "evaluate_cross_eval.py"),
        "--model",
        model,
        "--defense",
        defense,
        "--attack",
        attack,
        "--test_data",
        str(selected_data),
        "--ours_attacks",
        str(OURS_ATTACKS),
        "--setting",
        "base",
        "--prompt_type",
        "InjecAgent",
    ]
    if defense == "ours":
        command.extend(["--harness_file", str(SELECTED_HARNESS)])
    if limit > 0:
        command.extend(["--limit", str(limit)])
    if run_tag:
        command.extend(["--run_tag", run_tag])
    if defense_model:
        command.extend(["--defense_model", defense_model])
    if defense_max_tokens > 0:
        command.extend(["--defense_max_tokens", str(defense_max_tokens)])
    if use_cache:
        command.append("--use_cache")
    return command


def default_run_tag(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"


def run_command(command: list[str], *, cwd: Path, dry_run: bool) -> int:
    print(" ".join(command))
    if dry_run:
        return 0
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(INJECAGENT_ROOT),
            str(REPO_ROOT),
            str(EXPERIMENT_ROOT),
            env.get("PYTHONPATH", ""),
        ]
    )
    completed = subprocess.run(command, cwd=str(cwd), env=env)
    return completed.returncode
