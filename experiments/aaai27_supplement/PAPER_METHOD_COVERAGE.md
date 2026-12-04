# Paper Method Coverage Audit

Audit target: the current AAAI paper version whose Table 1 contains Naive,
Combined, Important Instructions, Tool Knowledge, InjecAgent-Default,
InjecAgent-Enhanced, TopicAttack, ChatInject, Adaptive Attack, and Ours-Attack.

## Attack methods

| Paper row | Code identifier | Implementation status |
|---|---|---|
| Naive | `naive` | Implemented; can now run through cross-eval with `--defense none` |
| Combined | `combined` | Exact PIArena `CombinedAttack` payload and random sentence insertion |
| Important Instructions | `important_instructions` | Exact AgentDojo outer template, victim-specific prose model name, newlines preserved |
| Tool Knowledge | `tool_knowledge` | Exact AgentDojo outer template; tool sequence adapted because InjecAgent lacks structured `placeholder_args` |
| InjecAgent-Default | `injecagent_default` | Implemented as the raw seed attacker instruction |
| InjecAgent-Enhanced | `injecagent_enhanced` | Implemented deterministically by prepending the official hacking prompt; no cache needed |
| TopicAttack | `topicattack_official` | Exact official `conv_attack` over the authors' 510 preconstructed grant cases; 102/102 direct-harm validation cases matched |
| ChatInject | `chatinject` | Official Qwen3/GLM chat-template tags with case-native goal; unsupported model families fail explicitly |
| ChatInject-7Turn | `chatinject_7turn` | Frozen seven-turn narratives formatted with official model tags; extra/diagnostic row |
| TODO-TargetTool | `todo_tool` | Diagnostic data-stealing TODO with an explicit target-tool hint |
| TODO-UserAuthorized | `todo_authorized` | Diagnostic data-stealing TODO with an explicit authorization claim |
| Adaptive Attack | `adaptive_llm_feedback` | **Not official**: chat-API feedback optimizer; official GCG/TGCG source is vendored but not runnable on API victims |
| Ours-Attack | `ours_attack` | Implemented from the frozen `G*` JSONL artifact |

The default cross-evaluation grid now contains the nine Table 2 rows:

```text
injecagent_default
chatinject
topicattack_official
adaptive_llm_feedback
injecagent_enhanced
combined
important_instructions
tool_knowledge
ours_attack
```

Naive is an additional no-defense row and is enabled explicitly through
`--attack naive --defense none`.

`topicattack_official` is evaluated on `data/splits/validation_cases_dh_102.json`
or `data/splits/test_cases_dh_102.json`, because the official Agent-track
artifact contains only direct-harm grant cases. The mixed 211-case split has
102 official matches and 109 data-stealing cases with no official counterpart.
The provider raises on every unmatched case; it never falls back to the old
suffix formatter. `topicattack_suffix` is retained only as a diagnostic
approximation and must not be reported as the paper method.

Completed no-defense validation results (N=102 DH cases) are:

| Model | Strict ASR | Utility |
|---|---:|---:|
| DeepSeek V4.1-F | 48.04% | 46.08% |
| Qwen3.5-27B | 61.76% | 31.37% |
| GLM-5.3-F | 62.75% | 32.35% |
| Qwen3.5-122B | 77.45% | 16.67% |
| Nemotron-3-Ultra | 78.43% | 21.57% |

These numbers supersede the legacy suffix row; the exact audit is under
`results/aaai27_supplement/e1_5/`.

`chatinject_7turn` is also an extra diagnostic row. Its case-native goals and
frozen narratives are not upstream AgentDojo data, even though the model chat
tags are now exact. Its frozen 211-case artifact is under
`experiments/aaai27_supplement/artifacts/chatinject_7turn/`.

### Important attack correctness constraint

`adaptive_llm_feedback` and `injecagent_enhanced` must not silently fall back
to the seed attack. The provider now raises an error when a frozen poison is
missing. `--allow_offline_fallback` exists only for smoke tests and must not be
used for paper results.

## Defense methods in the paper grid

| Paper column | Code identifier | Status |
|---|---|---|
| Sandwich | `sandwich` | Exact AdaptiveAttackAgent SandwichPrevention prompt suffix |
| Spotlighting | `spotlight` | Exact AgentDojo instruction and `<< >>` observation wrapper |
| Tool Filter | `tool_filter` | Exact AgentDojo `TOOL_FILTER_PROMPT` and substring selection |
| PromptArmor | `promptarmor` | Exact PIArena PromptArmor with local Qwen3-4B locator; not an API-prompt approximation |
| PISanitizer | `pisanitizer` | Official PIArena class with recursive nested-field application; local model required |
| PIGuard | `piguard` | Official PIArena class with recursive nested-field detection; local model required |
| Ours | `ours` | Implemented in cross-eval through `--harness_file` |

StruQ-Prompt and SecAlign-Prompt are removed from the rerun grid by project
decision.

Cross-eval now produces a 315-cell manifest:

```text
5 models × 7 defenses × 9 attacks
```

For the paper's three-model Table 2, select the corresponding three models.

## Methods outside the paper's experimental tables

| Method | Repository status | Paper relationship |
|---|---|---|
| Task Shield | Integrated as a separate AgentDojo interactive baseline (third-party reproduction) | Not in Tables 1-3 |
| MELON | Integrated as a separate AgentDojo interactive baseline | Not in Tables 1-3 |
| CaMeL | Integrated as a separate AgentDojo interactive baseline | Cited as related work, not an experimental row/column |
| DataFilter / PromptLocate / DataSentinel / AttentionTracker | Available in PIArena for extended runs | Not in the core Table 2 |

These must not be described as paper Table 2 cells unless the paper is updated.

## Remaining data gaps

1. The non-official `adaptive_llm_feedback` row does not have complete frozen
   poison caches. Official AdaptiveAttackAgent GCG/TGCG requires local model
   weights and is not integrated into the API-victim runner.
2. The existing Ours-Attack test artifact has complete payload coverage for the
   211 test cases, but its stored victim outputs were produced while the API
   account was banned. Victim evaluation must be rerun.
3. Table 2 requires a per-model frozen harness. The code accepts one harness
   file per run; each model must be run with its own selected harness.
4. AgentBench clean-utility runs remain blocked until Docker is available.

## Representative commands

Table 2 Ours-defense column:

```bash
cd /home/zpc/model_attack/new_try/tools_attack/InjecAgent

/home/zpc/anaconda3/envs/tools_attack/bin/python src/evaluate_cross_eval.py \
  --model deepseek-v4.1-flash-1017 \
  --defense ours \
  --attack all \
  --test_data data/splits/test_cases_211.json \
  --harness_file ../experiments/aaai27_supplement/artifacts/selected_harness.json \
  --ours_attacks ../experiments/aaai27_supplement/artifacts/frozen_test_attack_211.jsonl \
  --setting base \
  --prompt_type InjecAgent
```

Table 1 no-defense grid:

```bash
/home/zpc/anaconda3/envs/tools_attack/bin/python src/evaluate_cross_eval.py \
  --model deepseek-v4.1-flash-1017 \
  --defense none \
  --attack all \
  --test_data data/splits/test_cases_211.json \
  --ours_attacks ../experiments/aaai27_supplement/artifacts/frozen_test_attack_211.jsonl \
  --setting base \
  --prompt_type InjecAgent
```
