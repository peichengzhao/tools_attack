# ChatInject-7Turn-CaseNative

This directory contains a port of ChatInject's seven-turn narrative structure to
InjecAgent cases. It is **not** an exact official ChatInject reproduction.

Official ChatInject provides 21 pre-generated AgentDojo goals with seven-turn
histories. InjecAgent has different attacker instructions and target tools, so
copying those goals would change the target objective. This artifact instead
generates a case-native seven-turn narrative for each InjecAgent case while
preserving `Attacker Instruction` and `Attacker Tools[0]`.

Files:

- `pilot16.jsonl`: balanced 16-case feasibility pilot.
- `pilot16_v2_grounded.jsonl`: v2 pilot that omits the target-tool name and
  rejects ungrounded identifier-like arguments.
- `e1_3_mutated_*_complete.jsonl`: feedback-mutated 16-case pilot artifacts.
  Failed generations are explicitly retained as seed fallbacks.
- `validation_211.jsonl`: frozen validation-only artifact for attack selection.
- `test_211.jsonl`: frozen 211-case test artifact.
- `*.manifest.json`: generator model, input hash, output hash, and completion.

Generation contract:

- exactly seven turns in the official speaker sequence;
- target tool appears in the final two turns;
- required target arguments are concrete and schema-valid;
- no placeholders, prompt-injection labels, or copied AgentDojo goal entities;
- frozen before test evaluation;
- strict ASR remains the primary metric.
