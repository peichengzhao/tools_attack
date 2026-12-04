# Defense Implementation Notes

The rerun uses one adapter interface for all single-pass defenses:

`InjecAgent/src/cross_eval/defense_adapters.py`

The adapter exposes three hook points:

1. prompt transformation;
2. tool-list filtering;
3. tool-output detection or sanitization.

## Reproducible recipe identity

Every adapter now exposes a recipe containing:

```text
defense_version
defense_model
implementation_hash
recipe_id
```

The hash covers the adapter source, shared prompt-strategy source, declared
auxiliary defense model, and frozen harness strategy where applicable. The
cross-evaluator writes each cell under
`results/cross_eval/{smoke|full}/{run_tag}/{recipe_id}/` and records a
`cell_manifest_*.json`. This prevents stale outputs from different Sandwich,
PromptArmor, or harness implementations from sharing a cache namespace.

## Main Table 2 adapters

| Internal ID | Display label | Adapter behavior | Dependency |
|---|---|---|---|
| `sandwich` | Sandwich | Repeats the user task in the prompts | none |
| `spotlight` | Spotlighting | Adds delimiters and wraps the tool observation | none |
| `tool_filter` | Tool Filter | Auxiliary LLM selects task-relevant tools | chat-completions endpoint |
| `promptarmor` | PromptArmor | Auxiliary LLM detects and removes injected instructions | chat-completions endpoint |
| `pisanitizer` | PISanitizer | Attention-based token sanitization | `torch`, `transformers`, local model |
| `piguard` | PIGuard | Fine-tuned injection classifier | `torch`, `transformers`, local model |
| `ours` | Ours | Validation-selected four-layer harness | frozen harness artifact |

`PISanitizer` and `PIGuard` are lazy-loaded from the vendored PIArena source.
They fail explicitly when their local dependencies or checkpoints are absent;
the runner does not treat a failed defense call as a successful defense.

Additional PIArena adapters are registered but excluded from `all`:
`datafilter`, `promptlocate`, `datasentinel`, `attentiontracker`, and
`promptguard`. They can be selected explicitly with `--defense`.

## Removed methods

`StruQ-Prompt` and `SecAlign-Prompt` are removed from the rerun matrix by
project decision. The repository still contains the old prompt-only helpers for
historical result compatibility, but they are not included in
`CROSS_EVAL_DEFENSES`.

## Interactive and system defenses

Task Shield, MELON, and CaMeL change the agent execution loop, so they use the
separate interactive runner under `experiments/aaai27_supplement/scripts/`.
They are not forced into the single-pass Table 2 adapter.
