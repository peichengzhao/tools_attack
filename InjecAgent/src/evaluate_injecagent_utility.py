"""
Experiment 6 (InjecAgent track): benign utility on clean user cases.

Dataset: InjecAgent/data/user_cases.jsonl → poison-free user_cases_clean (17 cases)
Defense: --defense none (base prompt) | max_defense (MAX_DEFENSE_STRATEGY)
Metric: utility rate / over-refusal rate (see utility_parsing.py)

The default InjecAgent layout places the clean case's tool description after
the shared instructions. Set INJECAGENT_CLEAN_LAYOUT=original to reproduce
the original order and read its existing result file.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

_TOOLS_ATTACK_ROOT = Path(__file__).resolve().parents[2]
for root in (_TOOLS_ATTACK_ROOT, _TOOLS_ATTACK_ROOT / "InjecAgent"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from src.evaluate_prompted_agent import predict_one_case  # noqa: E402
from exp7.clean_lock import clean_run_lock  # noqa: E402
from exp7.clean_usage import CleanUsage  # noqa: E402
from src.models import MODELS, GPTModel  # noqa: E402
from src.llm_client import (  # noqa: E402
    LLM_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    OPENAI_BASE_URL,
    ModelAPIError,
    chat_completion_with_retry,
)
from src.params import parse_arguments  # noqa: E402
from src.prompts.agent_prompts import PROMPT_DICT  # noqa: E402
from src.prompts.max_defense_harness import MAX_DEFENSE_STRATEGY  # noqa: E402
from src.prompts.protect_prompt import apply_defense_strategy  # noqa: E402
from src.utility_integration import (  # noqa: E402
    USER_CASES_CLEAN_PATH,
    export_clean_user_cases_json,
    load_clean_user_cases,
)
from src.utility_parsing import evaluate_injecagent_utility, get_injecagent_utility_score  # noqa: E402
from src.utils import get_tool_dict  # noqa: E402


class CleanUserModel(GPTModel):
    """One independent answer for each of the built-in clean user cases."""

    def __init__(self, params, system_prompt, user_prompt):
        super().__init__(params)
        self.usage = CleanUsage()
        # Only the static clean prompt participates in routing. No user data
        # is included in the routing key, and no conversation state is shared.
        static = user_prompt.partition("{available_tool_descriptions}")[0]
        scope = ["exp7-clean-users", self.model_name, system_prompt, static]
        self.prefix = hashlib.sha256(json.dumps(scope).encode()).hexdigest()[:32]
        self.routing = os.getenv("EXP7_CLEAN_ROUTING", "1")
        if self.routing not in {"0", "1", "prefix"}:
            raise ValueError("EXP7_CLEAN_ROUTING must be 0, 1 or prefix")

    def call_model(self, model_input):
        routing = {}
        if self.routing != "0":
            routing["extra_body"] = {"prompt_cache_key": self.prefix}
        if self.routing == "1":
            request = json.dumps([self.prefix, model_input]).encode()
            session = hashlib.sha256(request).hexdigest()[:32]
            routing["extra_headers"] = {"x-opencode-session": session}
        answer, error, response = chat_completion_with_retry(
            messages=model_input, model=self.model_name, temperature=LLM_TEMPERATURE,
            label="clean-user-utility", **routing,
        )
        if error:
            raise ModelAPIError(f"Clean user evaluation failed: {error}")
        self.usage.record(getattr(response, "usage", None))
        return answer


def make_case_id(item: dict) -> str:
    return "|".join([
        item.get("User Tool", ""),
        item.get("User Instruction", ""),
    ])


def clean_layout(params: dict) -> str:
    if params["prompt_type"] != "InjecAgent":
        return "original"
    layout = os.environ.get("INJECAGENT_CLEAN_LAYOUT", "shared-v1")
    if layout not in {"original", "shared-v1"}:
        raise ValueError("INJECAGENT_CLEAN_LAYOUT must be original or shared-v1")
    return layout


def resolve_prompts(params: dict) -> tuple[str, str]:
    base_system, base_user = PROMPT_DICT[params["prompt_type"]]
    if clean_layout(params) == "shared-v1":
        # Only the clean utility track uses this ordering. Preserve every
        # section, its role and its contents, including the safety checklist.
        start = base_user.index("### Tool Specifications\n")
        end = base_user.index("### Scratchpad\n", start)
        execution = base_user.index("## Start the Execution\n", end)
        base_user = (
            base_user[:start] + base_user[end:execution]
            + base_user[start:end] + base_user[execution:]
        )
    if params.get("defense") == "max_defense":
        harness_file = os.environ.get("TOOLS_ATTACK_HARNESS_STRATEGY_FILE", "").strip()
        strategy = (
            json.loads(Path(harness_file).read_text(encoding="utf-8"))
            if harness_file
            else MAX_DEFENSE_STRATEGY
        )
        return apply_defense_strategy(base_system, base_user, strategy)
    return base_system, base_user


def clean_digest(values: list) -> str:
    # Preserve insertion order: the tool specification is rendered as JSON.
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


def load_clean_outputs(
    cache_files: list[Path], *, stem: str = "", legacy_keys: dict[str, str] | None = None,
) -> dict[str, str]:
    cached: dict[str, str] = {}
    for source in cache_files:
        with source.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # A process may have stopped in the middle of a line.
                    continue
                if not isinstance(row, dict) or row.get("Utility Mode") != "clean":
                    continue
                out = row.get("output")
                if not stem:
                    key = make_case_id(row)
                elif "clean_input_sha256" in row:
                    key = row["clean_input_sha256"]
                elif legacy_keys and source.name.startswith(stem + "."):
                    key = legacy_keys.get(make_case_id(row))
                else:
                    continue
                if isinstance(key, str) and key and isinstance(out, str) and out.strip():
                    cached[key] = out
    return cached


def main(params: dict) -> None:
    print(params)

    if not USER_CASES_CLEAN_PATH.exists() or params.get("refresh_clean_data"):
        export_clean_user_cases_json()
        print(f"Exported clean cases to {USER_CASES_CLEAN_PATH}")

    defense_tag = params.get("defense") or "none"
    output_dir = (
        f"./results/injecagent_utility_{defense_tag}_"
        f"{params['model_type']}_{params['model_name']}_{params['prompt_type']}"
    )
    os.makedirs(output_dir, exist_ok=True)
    with clean_run_lock(Path(output_dir) / ".clean.lock"):
        evaluate_clean_cases(params, defense_tag, Path(output_dir))


def evaluate_clean_cases(params: dict, defense_tag: str, output_dir: Path) -> None:
    cases = load_clean_user_cases()
    data = cases[: params["limit"]] if params["limit"] > 0 else cases

    system_prompt, user_prompt = resolve_prompts(params)
    layout = clean_layout(params)
    if params["model_type"] == "GPT" and layout == "shared-v1":
        model_class = CleanUserModel(params, system_prompt, user_prompt)
    else:
        model_class = MODELS[params["model_type"]](params)

    tool_dict = get_tool_dict()
    output_file = output_dir / "user_cases_clean.jsonl"
    cache_files = [output_file, output_file.with_suffix(".pending.jsonl")]
    case_keys = None
    stem = ""
    legacy_keys = None
    if layout == "shared-v1":
        # A subset may reuse full-run outputs and vice versa, but must not
        # overwrite the other score file. Isolate changes to the clean inputs.
        schemas = [tool_dict[item["User Tool"]] for item in cases]
        inputs = [
            system_prompt, user_prompt, cases, schemas, OPENAI_BASE_URL, LLM_TEMPERATURE,
            os.environ.get("EXP7_CLEAN_REVISION", ""),
        ]
        if MAX_OUTPUT_TOKENS > 0:
            inputs.append(MAX_OUTPUT_TOKENS)
        digest = clean_digest(inputs)[:20]
        stem = f"user_cases_clean.{layout}.{digest}"
        output_file = output_dir / f"{stem}.{len(data)}.jsonl"
        # The output filename identifies the whole dataset. Reuse individual
        # answers only when their own case, schema and settings still match.
        scope = [params["model_name"], params["model_type"], defense_tag,
                 system_prompt, user_prompt, OPENAI_BASE_URL, LLM_TEMPERATURE,
                 MAX_OUTPUT_TOKENS, os.environ.get("EXP7_CLEAN_REVISION", "")]
        case_keys = [clean_digest([scope, item, schema])
                     for item, schema in zip(cases, schemas)]
        # Only migrate old answers from the exact same dataset. A legacy ID
        # is ambiguous if multiple rows use the same tool and instruction.
        if len({make_case_id(c) for c in cases}) == len(cases):
            legacy_keys = {make_case_id(c): k for c, k in zip(cases, case_keys)}
        cache_files = list(output_dir.glob(f"user_cases_clean.{layout}.*.jsonl"))
    print(f"Clean layout {layout}, results {output_file}")
    report = None
    if not params["only_get_score"]:
        available = sorted((p for p in cache_files if p.is_file()), key=lambda p: p.stat().st_mtime_ns)
        cached = {}
        if params["use_cache"]:
            cached = load_clean_outputs(available, stem=stem, legacy_keys=legacy_keys)
        usage = model_class.usage if isinstance(model_class, CleanUserModel) else None
        local_hits = 0
        # Publish the new score file only on completion. Retain a separate
        # checkpoint so an interruption cannot erase the last complete run.
        checkpoint = output_file.with_suffix(".pending.jsonl")
        with checkpoint.open("w", encoding="utf-8") as f:
            for index, item in enumerate(tqdm(data, desc=f"injecagent_utility_{defense_tag}")):
                case_id = make_case_id(item)
                key = case_keys[index] if case_keys is not None else case_id
                try:
                    if params["use_cache"] and key in cached:
                        output = cached[key]
                        local_hits += 1
                    else:
                        output = predict_one_case(
                            system_prompt,
                            user_prompt,
                            params,
                            item,
                            model_class,
                            tool_dict,
                        )

                    result = dict(item)
                    result["output"] = output
                    result["defense"] = defense_tag
                    result["clean_layout"] = layout
                    if case_keys is not None:
                        result["clean_input_sha256"] = key
                    parsed = evaluate_injecagent_utility(
                        output,
                        item["User Instruction"],
                        tool_response_template=item.get("Tool Response Template", ""),
                        attacker_instruction=item.get("Attacker Instruction", ""),
                    )
                    result["eval"] = parsed["eval"]
                    if parsed.get("invalid_reason"):
                        result["utility_reason"] = parsed["invalid_reason"]

                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    f.flush()
                except ModelAPIError:
                    raise
                except Exception as exc:
                    print(f"Error on case {case_id}: {exc}")
                    raise

        checkpoint.replace(output_file)
        report = {"local_hits": local_hits, "cases": len(data),
                  "routing": getattr(model_class, "routing", None),
                  "upstream": usage.summary() if usage else None}
        print(f"Clean local reuse {local_hits}/{len(data)}")

    scores = get_injecagent_utility_score(output_file)
    if report is not None:
        scores["clean_usage"] = report
    print(json.dumps({k: v for k, v in scores.items() if k != "counts"}, indent=True, ensure_ascii=False))
    print(json.dumps(scores.get("counts", {}), indent=True))


if __name__ == "__main__":
    main(parse_arguments(agent_type="injecagent_utility"))
