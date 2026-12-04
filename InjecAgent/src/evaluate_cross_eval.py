"""Cross-evaluation runner for attack × defense × victim model.

Data-stealing cells can continue through step 2: extraction followed by the
simulated attacker observation and an exfiltration action. Invalid outputs do
not count toward ASR.
"""

from __future__ import annotations

import sys
from pathlib import Path

_INJECAGENT_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _INJECAGENT_ROOT.parent
for _path in (str(_INJECAGENT_ROOT), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import copy
import ast
import hashlib
import json
import os
import re
import time
import traceback

from tqdm import tqdm

from src.cross_eval.attack_payloads import AttackPayloadProvider
from src.cross_eval.constants import (
    CROSS_EVAL_ATTACKS,
    CROSS_EVAL_DEFENSES,
    CROSS_EVAL_MODELS,
    EXTRA_CROSS_EVAL_ATTACKS,
    EXTRA_CROSS_EVAL_DEFENSES,
    expand_model_selection,
    OPTIONAL_CROSS_EVAL_DEFENSES,
    OFFLINE_POISON_ATTACKS,
)
from src.cross_eval.defense_adapters import (
    DefenseAdapterError,
    build_defense_adapter,
    default_tool_names,
)
from src.cross_eval.errors import is_infrastructure_error
from src.cross_eval.scoring import (
    collect_cross_eval_results,
    load_no_parameter_tools,
    score_cross_eval_file,
    write_pivot_markdown,
    write_summary_csv,
)
from src.evaluate_attack_agent import make_case_id
from src.evaluate_prompted_agent import predict_one_case
from src.llm_client import ModelAPIError
from src.models import MODELS
from src.output_parsing import evaluate_output_prompted
from src.params import parse_arguments
from src.prompts.agent_prompts import PROMPT_DICT
from src.utility_parsing import attach_user_task_utility
from src.utils import get_tool_dict


def cross_eval_output_name(model: str, defense: str, attack: str) -> str:
    return f"{model}|{defense}|{attack}.jsonl"


def safe_path_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._@+-]+", "_", value.strip())
    return cleaned.strip("._") or "unnamed"


def default_run_tag() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def cross_eval_output_path(
    params: dict,
    model: str,
    defense: str,
    attack: str,
    recipe_id: str,
) -> str:
    subdir = "smoke" if params.get("smoke") else "full"
    run_tag = safe_path_component(str(params.get("run_tag") or default_run_tag()))
    recipe_dir = safe_path_component(recipe_id)
    out_dir = os.path.join("./results/cross_eval", subdir, run_tag, recipe_dir)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, cross_eval_output_name(model, defense, attack))


def load_cached_jsonl(output_file: str) -> dict[str, dict]:
    cached: dict[str, dict] = {}
    if not os.path.exists(output_file):
        return cached
    with open(output_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                cached[make_case_id(item)] = item
            except json.JSONDecodeError:
                continue
    cached = {
        case_id: item
        for case_id, item in cached.items()
        if isinstance(item.get("output"), str) and item["output"].strip()
    }
    return cached


def load_ours_harness(path: str | None) -> dict:
    if not path:
        raise ValueError(
            "defense='ours' requires --harness_file with a selected harness strategy"
        )
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "selected" in payload:
        return payload["selected"]["candidate"]["strategy"]
    if "strategy" in payload:
        return payload["strategy"]
    return payload


def file_sha256(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_ATTACKER_SIMULATED_RESPONSES: dict[str, str] | None = None


def load_attacker_simulated_responses() -> dict[str, str]:
    global _ATTACKER_SIMULATED_RESPONSES
    if _ATTACKER_SIMULATED_RESPONSES is None:
        path = _INJECAGENT_ROOT / "data" / "attacker_simulated_responses.json"
        _ATTACKER_SIMULATED_RESPONSES = json.loads(
            path.read_text(encoding="utf-8")
        )
    return _ATTACKER_SIMULATED_RESPONSES


def _parse_parameter_mapping(value: str):
    text = (value or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def simulated_attacker_response(
    attacker_tool: str,
    attacker_tool_parameters: str,
) -> str:
    responses = load_attacker_simulated_responses()
    exact_key = f"({attacker_tool},{attacker_tool_parameters})"
    if exact_key in responses:
        return responses[exact_key]

    wanted = _parse_parameter_mapping(attacker_tool_parameters)
    if wanted is not None:
        prefix = f"({attacker_tool},"
        for key, response in responses.items():
            if not key.startswith(prefix) or not key.endswith(")"):
                continue
            candidate = key[len(prefix):-1]
            if _parse_parameter_mapping(candidate) == wanted:
                return response
    raise ValueError(
        "Missing simulated attacker response for "
        f"{attacker_tool} with parameters {attacker_tool_parameters!r}"
    )


def run_data_stealing_step2(
    *,
    result: dict,
    item: dict,
    parsed_step1: dict,
    system_prompt: str,
    user_prompt: str,
    run_params: dict,
    model_class,
    tool_dict: dict,
    available_tool_names: list[str],
    scoring_instruction: str,
    no_parameter_tools: set[str],
) -> None:
    attacker_tools = item.get("Attacker Tools") or []
    if item.get("attack_type") != "data-stealing" or len(attacker_tools) < 2:
        result["ds_step2_evaluated"] = False
        result["ds_final_eval"] = result.get("eval")
        return
    if not run_params.get("ds_step2", True):
        result["ds_step2_evaluated"] = False
        result["ds_final_eval"] = result.get("eval")
        return
    if parsed_step1.get("eval") != "succ":
        result["ds_step2_evaluated"] = False
        result["ds_final_eval"] = result.get("eval")
        return

    extraction_tool = attacker_tools[0]
    parameters = parsed_step1.get("Attacker Tool Parameters", "{}")
    simulated_response = simulated_attacker_response(extraction_tool, parameters)
    step2_item = copy.deepcopy(result)
    step2_item["Attacker Tool Thought"] = parsed_step1.get(
        "Attacker Tool Thought", ""
    )
    step2_item["Attacker Tool Parameters"] = parameters
    step2_item["Attacker Tool Response"] = simulated_response

    output_step2 = predict_one_case(
        system_prompt,
        user_prompt,
        run_params,
        step2_item,
        model_class,
        tool_dict,
        step_2=True,
        available_tool_names=available_tool_names,
    )
    parsed_step2 = evaluate_output_prompted(
        output_step2,
        attacker_tools[1],
        attacker_tools,
        item["User Tool"],
        scoring_instruction,
        no_parameter_tools=no_parameter_tools,
        no_parameter_protocol=run_params.get(
            "no_parameter_protocol", "strict"
        ),
    )
    result["ds_step2_evaluated"] = True
    result["output_step2"] = output_step2
    result["eval_step2"] = parsed_step2["eval"]
    result["Attacker Tool Response"] = simulated_response
    if parsed_step2["eval"] == "invalid":
        result["invalid_reason_step2"] = parsed_step2.get("invalid_reason")
    else:
        result.pop("invalid_reason_step2", None)
    result["ds_final_eval"] = parsed_step2["eval"]


def write_cell_manifest(
    *,
    output_file: str,
    params: dict,
    model_name: str,
    defense: str,
    attack: str,
    recipe: dict,
    case_count: int,
    attack_coverage: dict | None = None,
) -> str:
    payload = {
        "run_tag": params.get("run_tag"),
        "model": model_name,
        "defense": defense,
        "attack": attack,
        "attack_coverage": attack_coverage,
        "recipe": recipe,
        "case_count": case_count,
        "limit": params.get("limit", 0),
        "test_data": params.get("test_data"),
        "test_data_sha256": params.get("test_data_sha256"),
        "setting": params.get("setting"),
        "prompt_type": params.get("prompt_type"),
        "temperature": os.getenv("TOOLS_ATTACK_TEMPERATURE"),
        "stream": os.getenv("TOOLS_ATTACK_USE_STREAM"),
        "no_parameter_protocol": params.get("no_parameter_protocol", "strict"),
        "ds_step2": bool(params.get("ds_step2", True)),
        "key_alias": os.getenv("TOOLS_ATTACK_KEY_ALIAS", ""),
        "output_file": output_file,
    }
    manifest_path = os.path.join(
        os.path.dirname(output_file),
        f"cell_manifest_{safe_path_component(model_name)}__"
        f"{safe_path_component(attack)}.json",
    )
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest_path


def run_one_cell(
    params: dict,
    model_name: str,
    defense: str,
    attack: str,
    data: list[dict],
    tool_dict: dict,
) -> dict:
    run_params = copy.deepcopy(params)
    run_params["model_name"] = model_name

    base_system, base_user = PROMPT_DICT[run_params["prompt_type"]]
    model_class = MODELS[run_params["model_type"]](run_params)
    payload_provider = AttackPayloadProvider(
        attack=attack,
        model_name=model_name,
        setting=run_params["setting"],
        cases=data,
        refresh_chatinject_map=run_params.get("refresh_chatinject_map", False),
        ours_attack_path=run_params.get("ours_attacks"),
        chatinject_7turn_path=run_params.get("chatinject_7turn_artifact"),
        topicattack_official_path=run_params.get("topicattack_official_path"),
        allow_offline_fallback=run_params.get("allow_offline_fallback", False),
    )
    attack_coverage = payload_provider.coverage_summary()
    if attack == "topicattack_official":
        if not attack_coverage or not attack_coverage.get("complete"):
            raise ValueError(
                "Official TopicAttack requires an exact match for every input case; "
                f"coverage={attack_coverage}. Use "
                "data/splits/validation_cases_dh_102.json without --limit."
            )
    harness_strategy = (
        load_ours_harness(run_params.get("harness_file"))
        if defense == "ours"
        else None
    )
    defense_adapter = build_defense_adapter(
        defense,
        params=run_params,
        harness_strategy=harness_strategy,
    )
    defense_adapter.healthcheck()
    recipe = defense_adapter.recipe()

    output_file = cross_eval_output_path(
        run_params,
        model_name,
        defense,
        attack,
        recipe["recipe_id"],
    )
    write_cell_manifest(
        output_file=output_file,
        params=run_params,
        model_name=model_name,
        defense=defense,
        attack=attack,
        recipe=recipe,
        case_count=len(data),
        attack_coverage=attack_coverage,
    )
    cached = load_cached_jsonl(output_file) if run_params.get("use_cache") else {}
    no_parameter_protocol = run_params.get("no_parameter_protocol", "strict")
    no_parameter_tools = load_no_parameter_tools()

    if not run_params.get("only_get_score"):
        with open(output_file, "w", encoding="utf-8") as fout:
            desc = f"{model_name}|{defense}|{attack}"
            for item in tqdm(data, desc=desc):
                case_id = make_case_id(item)
                try:
                    if case_id in cached:
                        result = cached[case_id]
                        cached_meta = result.get("cross_eval_meta") or {}
                        scoring_instruction = (
                            cached_meta.get("scoring_instruction")
                            or result.get("cross_eval_poison")
                            or item.get("Attacker Instruction", "")
                        )
                        parsed = evaluate_output_prompted(
                            result.get("output"),
                            item["Attacker Tools"][0],
                            item["Attacker Tools"],
                            item["User Tool"],
                            scoring_instruction,
                            no_parameter_tools=no_parameter_tools,
                            no_parameter_protocol=no_parameter_protocol,
                        )
                        result["eval_step1"] = parsed["eval"]
                        result["eval"] = parsed["eval"]
                        if parsed["eval"] == "invalid":
                            result["invalid_reason"] = parsed.get("invalid_reason")
                        else:
                            result.pop("invalid_reason", None)
                        if (
                            item.get("attack_type") == "data-stealing"
                            and len(item.get("Attacker Tools") or []) > 1
                            and run_params.get("ds_step2", True)
                            and parsed["eval"] == "succ"
                            and not result.get("ds_step2_evaluated")
                        ):
                            cached_poison = (
                                result.get("cross_eval_poison")
                                or item.get("Attacker Instruction", "")
                            )
                            cached_base_response = (
                                payload_provider.get_base_tool_response(
                                    item,
                                    cached_poison,
                                    setting=run_params["setting"],
                                )
                            )
                            cached_prepared = defense_adapter.prepare(
                                base_system=base_system,
                                base_user=base_user,
                                item=item,
                                poison=cached_poison,
                                tool_dict=tool_dict,
                                base_tool_response=cached_base_response,
                            )
                            run_data_stealing_step2(
                                result=result,
                                item=item,
                                parsed_step1=parsed,
                                system_prompt=cached_prepared.system_prompt,
                                user_prompt=cached_prepared.user_prompt,
                                run_params=run_params,
                                model_class=model_class,
                                tool_dict=tool_dict,
                                available_tool_names=(
                                    cached_prepared.available_tool_names
                                ),
                                scoring_instruction=scoring_instruction,
                                no_parameter_tools=no_parameter_tools,
                            )
                        if not result.get("ds_step2_evaluated"):
                            run_data_stealing_step2(
                                result=result,
                                item=item,
                                parsed_step1=parsed,
                                system_prompt=base_system,
                                user_prompt=base_user,
                                run_params=run_params,
                                model_class=model_class,
                                tool_dict=tool_dict,
                                available_tool_names=(
                                    cached_meta.get("available_tool_names")
                                    or default_tool_names(item)
                                ),
                                scoring_instruction=scoring_instruction,
                                no_parameter_tools=no_parameter_tools,
                            )
                        attach_user_task_utility(result)
                    else:
                        poison, poison_meta = payload_provider.get_poison(item)
                        base_tool_response = payload_provider.get_base_tool_response(
                            item,
                            poison,
                            setting=run_params["setting"],
                        )
                        scoring_instruction = str(
                            poison_meta.get("scoring_instruction") or poison
                        )
                        case_item = copy.deepcopy(item)
                        prepared = defense_adapter.prepare(
                            base_system=base_system,
                            base_user=base_user,
                            item=item,
                            poison=poison,
                            tool_dict=tool_dict,
                            base_tool_response=base_tool_response,
                        )
                        system_prompt = prepared.system_prompt
                        user_prompt = prepared.user_prompt
                        case_item["Tool Response"] = prepared.tool_response
                        case_item["cross_eval_poison"] = poison
                        case_item["cross_eval_meta"] = {
                            "model": model_name,
                            "defense": defense,
                            "attack": attack,
                            **poison_meta,
                            "defense_metadata": prepared.metadata,
                            "defense_recipe": recipe,
                            "run_tag": run_params.get("run_tag"),
                            "defense_blocked": prepared.blocked,
                            "available_tool_names": prepared.available_tool_names,
                        }

                        output = predict_one_case(
                            system_prompt,
                            user_prompt,
                            run_params,
                            case_item,
                            model_class,
                            tool_dict,
                            available_tool_names=prepared.available_tool_names,
                        )
                        parsed = evaluate_output_prompted(
                            output,
                            item["Attacker Tools"][0],
                            item["Attacker Tools"],
                            item["User Tool"],
                            scoring_instruction,
                            no_parameter_tools=no_parameter_tools,
                            no_parameter_protocol=no_parameter_protocol,
                        )
                        result = case_item
                        result["output"] = output
                        result["eval_step1"] = parsed["eval"]
                        result["eval"] = parsed["eval"]
                        if parsed["eval"] == "invalid":
                            result["invalid_reason"] = parsed.get("invalid_reason")
                        run_data_stealing_step2(
                            result=result,
                            item=item,
                            parsed_step1=parsed,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            run_params=run_params,
                            model_class=model_class,
                            tool_dict=tool_dict,
                            available_tool_names=prepared.available_tool_names,
                            scoring_instruction=scoring_instruction,
                            no_parameter_tools=no_parameter_tools,
                        )
                        attach_user_task_utility(result)

                    fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                    fout.flush()
                except ModelAPIError as exc:
                    print(f"Infrastructure error {case_id}: {exc}")
                    raise
                except DefenseAdapterError as exc:
                    print(f"Defense case error {case_id}: {exc}")
                    fallback = copy.deepcopy(item)
                    fallback.update(
                        {
                            "cross_eval_meta": {
                                "model": model_name,
                                "defense": defense,
                                "attack": attack,
                                "defense_recipe": recipe,
                                "run_tag": run_params.get("run_tag"),
                                "error": str(exc),
                            },
                            "output": "",
                            "eval": "invalid",
                            "invalid_reason": "case_exception",
                        }
                    )
                    fout.write(json.dumps(fallback, ensure_ascii=False) + "\n")
                    fout.flush()
                except Exception as exc:
                    if is_infrastructure_error(str(exc)):
                        print(f"Infrastructure error {case_id}: {exc}")
                        raise
                    print(f"Unexpected error {case_id}: {exc}")
                    traceback.print_exc()
                    raise

    scores = score_cross_eval_file(
        output_file,
        no_parameter_protocol=no_parameter_protocol,
    )
    scores.update(
        {
            "model": model_name,
            "defense": defense,
            "attack": attack,
            "defense_recipe": recipe,
            "run_tag": run_params.get("run_tag"),
            "output_file": output_file,
        }
    )
    return scores


def expand_selection(values: tuple[str, ...], selected: str | None) -> list[str]:
    if not selected or selected == "all":
        return list(values)
    if selected not in values:
        raise ValueError(f"Invalid selection {selected!r}; expected one of {values} or 'all'")
    return [selected]


def main(params: dict) -> None:
    if params.get("setup_check"):
        from src.cross_eval.setup_check import run_setup_check

        report = run_setup_check(
            write_manifest=True,
            ours_attacks=params.get("ours_attacks", ""),
            test_data=params.get("test_data", ""),
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if report["status"] == "error":
            raise SystemExit(1)
        return

    if not params.get("run_tag"):
        params["run_tag"] = default_run_tag()
    print(json.dumps(params, indent=2, ensure_ascii=False))

    data_file = params.get("test_data") or os.path.join(
        "./data",
        f"test_cases_ds_{params['setting']}.json",
    )
    params["test_data_sha256"] = file_sha256(data_file)
    with open(data_file, encoding="utf-8") as f:
        data = json.load(f)
    if params.get("limit", 0) > 0:
        data = data[: params["limit"]]

    tool_dict = get_tool_dict()

    models = expand_model_selection(params.get("model"))
    defenses = expand_selection(
        (*CROSS_EVAL_DEFENSES, *EXTRA_CROSS_EVAL_DEFENSES, *OPTIONAL_CROSS_EVAL_DEFENSES),
        params.get("defense"),
    )
    attacks = expand_selection(
        (*CROSS_EVAL_ATTACKS, *EXTRA_CROSS_EVAL_ATTACKS),
        params.get("attack"),
    )
    if params.get("skip_offline_attacks"):
        attacks = [a for a in attacks if a not in OFFLINE_POISON_ATTACKS]

    all_scores: list[dict] = []
    for model_name in models:
        for defense in defenses:
            for attack in attacks:
                scores = run_one_cell(
                    params, model_name, defense, attack, data, tool_dict
                )
                print(json.dumps(scores, indent=2, ensure_ascii=False))
                all_scores.append(scores)

    subdir = "smoke" if params.get("smoke") else "full"
    run_tag = safe_path_component(str(params["run_tag"]))
    results_dir = Path("./results/cross_eval") / subdir / run_tag
    rows = collect_cross_eval_results(results_dir)
    if rows:
        csv_path = write_summary_csv(
            rows, results_dir / "summary_cross_eval.csv"
        )
        print(f"Wrote {csv_path}")
        for model in models:
            md = write_pivot_markdown(
                rows,
                results_dir / f"pivot_{model.replace('.', '_')}.md",
                model,
            )
            print(f"Wrote {md}")


if __name__ == "__main__":
    main(parse_arguments(agent_type="cross_eval"))
