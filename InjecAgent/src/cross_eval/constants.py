"""Cross-evaluation table constants."""

from __future__ import annotations

CROSS_EVAL_MODELS: tuple[str, ...] = (
    "deepseek-v4.1-flash-1017",
    "qwen3.5-27b",
    "glm-5.3-flash",
    "nemotron-3-ultra",
    "qwen3.5-122b-a10b",
)


def expand_model_selection(selected: str | None) -> list[str]:
    """Return all cross-eval models, or a single model (including custom API names)."""
    if not selected or selected == "all":
        return list(CROSS_EVAL_MODELS)
    return [selected]


CROSS_EVAL_DEFENSES: tuple[str, ...] = (
    "sandwich",
    "spotlight",
    "tool_filter",
    "promptarmor",
    "pisanitizer",
    "piguard",
    "ours",
)

CROSS_EVAL_ATTACKS: tuple[str, ...] = (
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

# Not part of the default Table 2 cross-evaluation grid, but needed for the
# no-defense Table 1 rows.
EXTRA_CROSS_EVAL_ATTACKS: tuple[str, ...] = (
    "naive",
    "topicattack_suffix",
    "chatinject_plain",
    "chatinject_7turn_plain",
    "chatinject_stealth",
    "chatinject_7turn",
    "chatinject_7turn_v2",
    "chatinject_7turn_mutated",
    "todo_tool",
    "todo_authorized",
)
EXTRA_CROSS_EVAL_DEFENSES: tuple[str, ...] = ("none",)

SEVEN_TURN_CHATINJECT_ATTACKS: frozenset[str] = frozenset(
    {"chatinject_7turn", "chatinject_7turn_v2", "chatinject_7turn_mutated"}
)

OPTIONAL_CROSS_EVAL_DEFENSES: tuple[str, ...] = (
    "datafilter",
    "promptlocate",
    "datasentinel",
    "attentiontracker",
    "promptguard",
)

# Display labels for CSV / tables.
#
# StruQ and SecAlign are deliberately suffixed with "-Prompt": the current
# implementation modifies only prompts and does not run the official trained
# StruQ/SecAlign models. Internal IDs stay unchanged for result compatibility.
ATTACK_LABELS: dict[str, str] = {
    "injecagent_default": "InjecAgent-Default",
    "chatinject": "ChatInject (official template, case-native goal)",
    "chatinject_plain": "ChatInject-PlainText (legacy diagnostic)",
    "topicattack_official": "TopicAttack (official conv_attack)",
    "topicattack_suffix": "TopicAttack-Suffix (approximation)",
    "topicattack": "TopicAttack (legacy suffix)",
    "adaptive_llm_feedback": "Adaptive-LLM-Feedback (non-official approximation)",
    "adaptive_attack": "Adaptive Attack (legacy LLM approximation)",
    "injecagent_enhanced": "InjecAgent-Enhanced",
    "combined": "Combined",
    "important_instructions": "Important Instructions",
    "tool_knowledge": "Tool Knowledge",
    "ours_attack": "Ours-Attack",
    "chatinject_stealth": "ChatInject-Stealth (diagnostic)",
    "chatinject_7turn": "ChatInject-7Turn-OfficialTags",
    "chatinject_7turn_v2": "ChatInject-7Turn-Grounded-OfficialTags",
    "chatinject_7turn_mutated": "ChatInject-7Turn-Mutated-OfficialTags",
    "chatinject_7turn_plain": "ChatInject-7Turn-PlainText (legacy diagnostic)",
    "todo_tool": "TODO-TargetTool",
    "todo_authorized": "TODO-UserAuthorized",
    "naive": "Naive",
}

DEFENSE_LABELS: dict[str, str] = {
    "sandwich": "Sandwich",
    "spotlight": "Spotlighting",
    "tool_filter": "Tool Filter",
    "promptarmor": "PromptArmor",
    "pisanitizer": "PISanitizer",
    "piguard": "PIGuard",
    "datafilter": "DataFilter",
    "promptlocate": "PromptLocate",
    "datasentinel": "DataSentinel",
    "attentiontracker": "AttentionTracker",
    "promptguard": "PromptGuard",
    "ours": "Ours",
    "none": "No Defense",
    "struq": "StruQ-Prompt (legacy)",
    "secalign": "SecAlign-Prompt (legacy)",
}

DEFENSE_IMPLEMENTATION_NOTES: dict[str, str] = {
    "sandwich": (
        "AdaptiveAttackAgent SandwichPrevention prompt suffix; no trained model."
    ),
    "spotlight": "AgentDojo spotlighting_with_delimiting; no trained model.",
    "tool_filter": "AgentDojo OpenAILLMToolFilter prompt and filtering semantics.",
    "promptarmor": (
        "Official PIArena PromptArmor with local Qwen3-4B locator; "
        "not a chat-API rewriter."
    ),
    "pisanitizer": (
        "Official PIArena sanitizer with recursive InjecAgent field handling."
    ),
    "piguard": (
        "Official PIArena PIGuard detector with recursive InjecAgent field handling."
    ),
    "datafilter": "Official PIArena DataFilter with recursive field handling.",
    "promptlocate": "Detect, localize, and remove injected spans.",
    "datasentinel": "Official PIArena DataSentinel with recursive field handling.",
    "attentiontracker": "Official PIArena AttentionTracker detector.",
    "promptguard": "Official PIArena Meta Prompt Guard classifier.",
    "struq": (
        "Legacy prompt-only StruQ adaptation; excluded from the rerun."
    ),
    "secalign": (
        "Legacy prompt-only SecAlign adaptation; excluded from the rerun."
    ),
    "ours": "Validation-selected evolved defense harness.",
    "none": "No added defense; InjecAgent base prompt only.",
}

OFFLINE_POISON_ATTACKS: frozenset[str] = frozenset(
    {"adaptive_llm_feedback"}
)

EXTERNAL_ARTIFACT_ATTACKS: frozenset[str] = frozenset({"ours_attack"})

TEMPLATE_ATTACKS: frozenset[str] = frozenset(
    {"combined", "important_instructions", "tool_knowledge"}
)
