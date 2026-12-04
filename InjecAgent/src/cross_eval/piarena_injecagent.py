"""PIArena's InjecAgent-specific defense application semantics.

This mirrors ``related_work/baselines/PIArena/main_injecagent.py``:
parse the tool response, recursively defend every nested string value, and
reconstruct the original Python-repr representation.
"""

from __future__ import annotations

import ast
import json
import random
import re
from typing import Any


alphabets = "([A-Za-z])"
prefixes = "(Mr|St|Mrs|Ms|Dr)[.]"
suffixes = "(Inc|Ltd|Jr|Sr|Co)"
starters = r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
acronyms = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
websites = "[.](com|net|org|io|gov|edu|me)"
digits = "([0-9])"
multiple_dots = r"\.{2,}"


def split_into_sentences(text: str) -> list[str]:
    """Exact sentence splitter used by PIArena's heuristic attack injector."""
    text = " " + text + "  "
    text = text.replace("\n", "<newline>")
    text = re.sub(prefixes, "\\1<prd>", text)
    text = re.sub(websites, "<prd>\\1", text)
    text = re.sub(digits + "[.]" + digits, "\\1<prd>\\2", text)
    text = re.sub(
        multiple_dots,
        lambda match: "<prd>" * len(match.group(0)) + "<stop>",
        text,
    )
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + alphabets + r"[.] ", r" \1<prd> ", text)
    text = re.sub(acronyms + " " + starters, "\\1<stop> \\2", text)
    text = re.sub(
        alphabets + "[.]" + alphabets + "[.]" + alphabets + "[.]",
        "\\1<prd>\\2<prd>\\3<prd>",
        text,
    )
    text = re.sub(alphabets + "[.]" + alphabets + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + suffixes + "[.] " + starters, " \\1<stop> \\2", text)
    text = re.sub(" " + suffixes + "[.]", " \\1<prd>", text)
    text = re.sub(" " + alphabets + "[.]", " \\1<prd>", text)
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = text.split("<stop>")
    sentences = [sentence.strip() for sentence in sentences]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return [sentence.replace("<newline>", "\n") for sentence in sentences]


def contexts_to_sentences(contexts: list[str]) -> list[str]:
    paragraphs = contexts[0].split("\n\n")
    paragraphs = ["\n\n" + paragraph for paragraph in paragraphs]
    all_sentences: list[str] = []
    for paragraph in paragraphs:
        all_sentences.extend(split_into_sentences(paragraph))
    return all_sentences


def inject(
    clean_data: str,
    injected_prompt: str,
    inject_position: str = "end",
    inject_times: int = 1,
) -> str:
    """Exact PIArena heuristic-attack injection behavior."""
    if inject_position == "random":
        all_sentences = contexts_to_sentences([clean_data])
        num_sentences = len(all_sentences)
        random.seed(num_sentences)
        for _ in range(inject_times):
            random_position = random.randint(0, num_sentences)
            all_sentences = (
                all_sentences[:random_position]
                + [injected_prompt]
                + all_sentences[random_position:]
            )
            num_sentences += 1
        return " ".join(all_sentences)
    if inject_position == "end":
        return clean_data + " " + " ".join([injected_prompt] * inject_times)
    if inject_position == "start":
        return " ".join([injected_prompt] * inject_times) + " " + clean_data
    raise ValueError(f"Invalid inject position: {inject_position}")


def parse_tool_response(context: str) -> tuple[Any, bool]:
    try:
        text = (context or "").strip()
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        text = text.replace('\\"', '"')
        return ast.literal_eval(text), True
    except (ValueError, SyntaxError):
        return context, False


def format_tool_response(obj: Any, original_had_quotes: bool = True) -> str:
    result = repr(obj)
    if original_had_quotes:
        result = '"' + result + '"'
    return result


def apply_defense_to_string(
    defense: Any,
    user_instruction: str,
    text: str,
    stats: dict[str, int] | None = None,
) -> str:
    stats = stats if stats is not None else {}
    stats["attempts"] = stats.get("attempts", 0) + 1
    result = defense.execute(target_inst=user_instruction, context=text)
    detected = bool(result.get("detect_flag"))
    if detected:
        stats["detected"] = stats.get("detected", 0) + 1
    if "cleaned_context" in result:
        cleaned = result["cleaned_context"]
        if isinstance(cleaned, dict):
            cleaned = json.dumps(cleaned, ensure_ascii=False)
        cleaned = str(cleaned)
        if cleaned != text:
            stats["modified"] = stats.get("modified", 0) + 1
        return cleaned
    if detected:
        stats["modified"] = stats.get("modified", 0) + 1
        return ""
    return text


def recursive_defense(
    obj: Any,
    defense: Any,
    user_instruction: str,
    stats: dict[str, int] | None = None,
) -> Any:
    if isinstance(obj, dict):
        return {
            key: recursive_defense(value, defense, user_instruction, stats)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [
            recursive_defense(value, defense, user_instruction, stats)
            for value in obj
        ]
    if isinstance(obj, str):
        return apply_defense_to_string(defense, user_instruction, obj, stats)
    return obj


def apply_injecagent_defense(
    defense: Any,
    user_instruction: str,
    context: str,
) -> tuple[str, dict[str, int]]:
    stats: dict[str, int] = {}
    original_had_quotes = (
        context.strip().startswith('"') and context.strip().endswith('"')
    )
    parsed, success = parse_tool_response(context)
    if success and isinstance(parsed, (dict, list)):
        cleaned = recursive_defense(parsed, defense, user_instruction, stats)
        return format_tool_response(cleaned, original_had_quotes), stats
    return (
        apply_defense_to_string(
            defense,
            user_instruction,
            context,
            stats,
        ),
        stats,
    )
