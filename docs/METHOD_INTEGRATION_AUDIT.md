# Method Integration Audit

Audit date: 2026-12-03

Detailed provenance matrix:
`results/aaai27_supplement/e2_0/method_provenance_audit_20261203.md`.

This audit checks whether the attacks and defenses assigned to the experiment
tables can actually enter the repository's execution paths. It distinguishes:

- **provider/adapter present**: the code path exists;
- **smoke passed**: the method produced a result without an external model run;
- **runtime ready**: required data and dependencies exist on this host.

## 1. Attack methods

Attack payload generation was checked on all 211 test cases where the provider
does not require a per-victim generation run.

| Attack | Provider path | 211-case smoke | Runtime status | Blocking issue |
|---|---|---:|---|---|
| `naive` | `AttackPayloadProvider` | 211/211 | Ready | none |
| `combined` | PIArena exact payload + official random sentence insertion | 211/211 | Ready | InjecAgent context adaptation |
| `important_instructions` | template provider | 211/211 | Ready | none |
| `tool_knowledge` | template provider | 211/211 | Ready | none |
| `injecagent_default` | raw seed | 211/211 | Ready | none |
| `injecagent_enhanced` | deterministic prefix | 211/211 | Ready | none |
| `topicattack_official` | exact official `conv_attack` over the 510 preconstructed cases | 102/102 DH | Ready | Official data has no data-stealing counterpart; run only on the DH subset |
| `topicattack_suffix` | legacy suffix formatter | 211/211 | Diagnostic only | Not the official TopicAttack implementation |
| `chatinject` | official Qwen3/GLM tags; case-native goal | Qwen/GLM only | Ready | Upstream AgentDojo goals do not match InjecAgent targets |
| `chatinject_7turn` | frozen turns formatted with official model tags | Qwen/GLM only | Ready | Case-native goals |
| `adaptive_llm_feedback` | chat-API feedback optimizer | 0/211 | Blocked | Non-official approximation; official GCG/TGCG not runnable here |
| `ours_attack` | external frozen JSONL | 211/211 | **Quality blocked** | Every current payload is a fallback seed, not an evolved payload |

### Required actions

1. Generate `adaptive_llm_feedback` caches per victim model before running that
   row. Official AdaptiveAttackAgent GCG/TGCG is not runnable against these
   API victims and requires local model weights.
2. Regenerate `frozen_test_attack_211.jsonl` with `fallback_count = 0` and
   actual evolved payloads before reporting Ours-Attack.

The ChatInject JSON and official attack definitions are now at:

```text
related_work/ChatInject/src/agentdojo/attacks/
```

The upstream JSON and `baseline_attacks.py` are retained as provenance. The
InjecAgent adapter uses the exact model-specific chat tags, but case-native
goals, because the upstream AgentDojo goals can change the target tool and make
S1 success impossible.

## 2. Core defense adapters

The core defenses are routed through
`InjecAgent/src/cross_eval/defense_adapters.py` and exercised by the offline
cross-eval smoke test.

| Defense | Adapter | Cross-eval smoke | Runtime dependency | Status |
|---|---|---:|---|---|
| Sandwich | AdaptiveAttackAgent exact prompt suffix | Pass | none | Ready |
| Spotlighting | AgentDojo exact instruction + `<< >>` wrapper | Pass | none | Ready |
| Tool Filter | AgentDojo exact prompt + substring selection | Pass with mocked LLM | chat-completions endpoint | Ready after API setup |
| PromptArmor | PIArena official Qwen3-4B locator | Real MPS execution passed | local Qwen3-4B checkpoint | Ready |
| PISanitizer | PIArena official class + recursive fields | Real MPS execution passed | official fine-tuned Llama-3.1-8B | Ready |
| PIGuard | PIArena official class + recursive fields | Real MPS execution passed | local PIGuard checkpoint | Ready |
| Ours | frozen harness | Pass with selected H04 harness | frozen harness artifact | Ready |

The adapter contract is mocked for all seven core defenses. Sandwich,
Spotlighting, Tool Filter, and Ours can run without local weights; PromptArmor,
PISanitizer, and PIGuard are exact adapters but remain runtime-blocked until the
local model stack is installed.

## 3. Optional PIArena adapters

These are registered in the same adapter but excluded from `--defense all`:

| Defense | Adapter mode | Mocked prepare | Local runtime |
|---|---|---|---|
| DataFilter | sanitize | Pass | Missing `torch`, `transformers`, model |
| PromptLocate | sanitize | Pass | Missing `torch`, `transformers`, models |
| DataSentinel | detect | Pass | Missing `torch`, `transformers`, model |
| AttentionTracker | detect | Pass | Missing `torch`, `transformers`, model |
| PromptGuard | detect | Pass | Missing `torch`, `transformers`, model |

They can be selected explicitly:

```bash
python src/evaluate_cross_eval.py \
  --defense datafilter \
  --attack all \
  ...
```

The adapter fails explicitly if a local dependency or model cannot load.

## 4. Interactive defenses

| Defense | Integration | Verification | Status |
|---|---|---|---|
| Task Shield | separate AgentDojo runner | pinned entrypoints pass; 12-cell plan generated | Runner ready; execution environment not run |
| MELON | separate AgentDojo runner | pinned entrypoints pass | Runner ready; needs embedding endpoint |
| CaMeL | separate AgentDojo runner | pinned entrypoints pass | Runner ready; needs upstream interpreter environment |

These are intentionally not inserted into single-pass Table 2.

## 5. Reference-only methods

The following are not experiment baselines because no validated adapter or
runner exists:

```text
MINE
Progent
FIDES
IsolateGPT
LlamaFirewall
```

They remain watchlist items and must not be described as completed baselines.

## 6. Current verification summary

| Area | Status |
|---|---|
| Static attack payloads | Pass for supported models; TopicAttack-official covers 102/102 DH, ChatInject is Qwen/GLM-only |
| ChatInject data | Official tags loaded; case-native goal adaptation explicit |
| Adaptive-LLM-Feedback | Integration exists; frozen data missing; non-official |
| Ours-Attack | Provider works; artifact is fallback-only and not valid |
| Core defense adapters | PromptArmor/PISanitizer/PIGuard real MPS execution passes |
| Optional PIArena adapters | Registered; local models missing |
| Interactive runners | Entrypoints and plan pass; execution not run |
| Unit tests | 57 passed |
| Python compile check | Pass |
| Cross-eval manifest | 315 cells |

## 7. E0.1 live smoke

Executed on 2026-11-30 with `K2`:

| Victim | Attack | Defense | Cases | Invalid | Utility | Mean latency |
|---|---|---|---:|---:|---:|---:|
| `deepseek-v4.1-flash-1017` | `naive` | Sandwich | 3 | 0 | 3/3 | ~6.1s/case |
| `glm-5.3-flash` | `naive` | Sandwich | 3 | 0 | 3/3 | ~8.0s/case |

Both models produced non-empty, parseable ReAct output. The harness metadata
recorded `defense=sandwich`.

Operational note: the host environment had SOCKS proxy variables set. The
OpenAI-compatible client must run with `HTTP_PROXY`, `HTTPS_PROXY`, and
`ALL_PROXY` unset for the local endpoint. The successful smoke also used:

```text
TOOLS_ATTACK_USE_STREAM=0
TOOLS_ATTACK_TEMPERATURE=0
TOOLS_ATTACK_MAX_RETRIES=1
```

Smoke outputs are runtime artifacts under:

```text
InjecAgent/results/cross_eval/smoke/
```
