# IPI Defense Methods for the Rerun

This document replaces the prompt-only `StruQ-Prompt` and `SecAlign-Prompt`
columns in the rerun matrix. The replacement is organized by mechanism and
execution protocol so that unlike systems are not put into one table.

## Design rule

Use three defense tables:

1. **Single-pass defenses**: modify, filter, sanitize, or detect the untrusted
   tool output before one victim response.
2. **Heavy detection/sanitization defenses**: require local detector or
   sanitizer models, GPU memory, or additional offline integration.
3. **Interactive/system defenses**: change the agent loop, tool permissions, or
   information-flow model. These are not directly comparable to single-pass
   prompt defenses.

## Table 1. Core single-pass defense matrix

These are the seven columns proposed for the main rerun table.

| Defense | Mechanism | Source | Runtime dependency | Priority |
|---|---|---|---|---|
| Sandwich | Exact AdaptiveAttackAgent `SandwichPrevention` reminder after the scratchpad | AdaptiveAttackAgent / InjecAgent | None | P0 |
| Spotlighting | Delimit and mark untrusted tool data | AgentDojo / Hines et al., arXiv:2403.14720 | None | P0 |
| Tool Filter | Exact AgentDojo `TOOL_FILTER_PROMPT` plus substring tool-name filtering | AgentDojo native defense | Same model endpoint | P0 |
| PromptArmor | Official PIArena PromptArmor locator detects and removes injected spans | PIArena / arXiv:2507.15219 | Local `Qwen/Qwen3-4B-Instruct-2507`, `torch`, `transformers` | P0 |
| PISanitizer | Identify and remove tokens with suspicious attention peaks before generation | arXiv:2511.10720 | Local HF model + GPU preferred | P1 |
| PIGuard / InjecGuard | Fine-tuned classifier detects injection while reducing trigger-word over-defense | arXiv:2410.22770 | Local HF classifier | P1 |
| Ours | Validation-selected evolved prompt harness | This project | Existing harness artifact | P0 |

Expected main-grid size:

```text
3 victim models × 7 defenses × 9 attacks × 211 test = 189 cells
39,879 victim runs
```

The `Ours` column remains the only defense that is co-evolved with the attack.
The other columns are fixed baselines.

## Table 2. Extended detector and sanitizer panel

Run these after the core matrix is stable. They overlap in mechanism with the
core detectors and sanitizers, so they are not all needed in the headline table.

| Defense | Mechanism | Source | Dependency | Suggested scope |
|---|---|---|---|---|
| DataFilter | Test-time model removes malicious instructions while preserving benign data | arXiv:2510.19207 | HF sanitizer model | One victim model first |
| PromptLocate | Detect, localize, and remove the injected span | arXiv:2510.12252 | Detector + locator models | One victim model first |
| DataSentinel | Detector trained to recognize injected instructions | arXiv:2504.11358 | Local detector checkpoint | One victim model first |
| AttentionTracker | Detect injection from attention-head distraction patterns | arXiv:2411.00348 | Local HF model + attention access | One victim model first |
| Prompt Guard 2 | Lightweight classifier detector | Meta Llama Prompt Guard 2 | Local classifier | Alternate to PIGuard |

The PIArena-backed optional IDs (`datafilter`, `promptlocate`, `datasentinel`,
`attentiontracker`, `promptguard`) are registered in the common defense adapter
and can be selected explicitly with `--defense`. They are excluded from the
default `all` selection because of their model and GPU cost.

Recommended extension:

```text
1 victim model × 4 defenses × 9 attacks × 211 test = 7,596 victim runs
```

## Table 3. Interactive and system-level defenses

These alter the execution loop or enforce a security policy outside the prompt.
They belong in a separate table with their native benchmark and protocol.

| Defense | Mechanism | Source | Integration status |
|---|---|---|---|
| Task Shield | Extract user tasks, check tool-output content and proposed tool calls for task alignment | arXiv:2412.16682 | Vendored AgentDojo reproduction |
| MELON | Re-execute with a masked user task; compare original and masked actions | arXiv:2502.05174 | Vendored official detector |
| CaMeL | Separate control/data flow and enforce capability policies | arXiv:2503.18813 | Vendored official research artifact |

Do not mix these rows into the single-pass Table 2. They have different
inference costs, failure modes, and utility baselines.

## Reference-only watchlist

These methods are relevant but are not part of the current experiment plan
because no adapter or runner has been validated:

| Method | Mechanism | Source | Reason not scheduled |
|---|---|---|---|
| MINE | Training-free relevance/mutual-information defense | arXiv:2611.34188 | Not vendored; no integration |
| Progent | Symbolic privilege rules over tool names and arguments | arXiv:2504.11703 | Needs external policy runtime |
| FIDES | Information-flow labels and deterministic policy enforcement | arXiv:2505.23643 | Needs external planner integration |
| IsolateGPT | Execution isolation between LLM apps and tools | arXiv:2403.04960 | Needs architecture-level integration |
| LlamaFirewall | Guardrail system combining PromptGuard 2, alignment checks, and code shields | arXiv:2505.03574 | No validated adapter in this repository |

## Table 4. Excluded from the rerun

| Method | Reason |
|---|---|
| StruQ-Prompt | Removed by project decision; the repository implementation was only a prompt approximation, not the trained StruQ model |
| SecAlign-Prompt | Removed by project decision; the repository implementation was only a prompt approximation, not the trained SecAlign/Meta-SecAlign model |
| Repeat User Prompt | Overlaps substantially with Sandwich; keep only one prompt-repetition baseline |

## Table 5. Recommended execution order

| Stage | Defenses | Models | Purpose |
|---|---|---|---|
| A | Sandwich, Spotlighting, Tool Filter, PromptArmor, Ours | 3 core models | Main comparison with low integration risk |
| B | Add PISanitizer, PIGuard | 3 core models | Complete the seven-column headline table |
| C | DataFilter, PromptLocate, DataSentinel, AttentionTracker, PromptGuard | 1 model | Extended mechanism comparison |
| D | Task Shield, MELON, CaMeL | AgentDojo suites | Interactive-defense table |

## Cost and comparability notes

- Tool Filter adds one chat-completion call per protected interaction.
- PromptArmor loads a local Qwen3-4B locator and adds one local model call per
  protected interaction.
- PISanitizer, PIGuard, DataFilter, PromptLocate, DataSentinel, and
  AttentionTracker require local models; their latency and GPU memory must be
  measured separately.
- Detection defenses often improve ASR by turning attacked cases into `invalid`
  or refusal outputs. Always report `invalid_rate` and clean utility.
- System-level defenses should not be ranked against prompt-only defenses
  without stating the protocol difference.
