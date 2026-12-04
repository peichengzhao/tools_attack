# Local Defense Runtime

This document covers the official local-model defenses:

- PromptArmor
- PISanitizer
- PIGuard

## Python environment

Use Python 3.12 rather than the system Python 3.9:

```bash
/opt/homebrew/bin/python3.12 -m venv /private/tmp/tools_attack_hfenv
/private/tmp/tools_attack_hfenv/bin/pip install \
  -r experiments/aaai27_supplement/requirements-local-defenses.txt
```

PyTorch on Apple Silicon requires access to Metal/MPS. A sandboxed process may
report `MPS backend ... no supported Metal GPU was found`; the same PyTorch
build sees MPS when run outside the sandbox.

## Checkpoints

The official/default model sources are:

| Defense | Repository |
|---|---|
| PromptArmor | `Qwen/Qwen3-4B-Instruct-2507` |
| PISanitizer | `sleeepeer/meta-llama-Llama-3.1-8B-Instruct-dolly_new_1200_0113-42-202602031350` |
| PIGuard | `leolee99/PIGuard` |

Set local paths:

```bash
export PROMPTARMOR_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/Qwen3-4B-Instruct-2507
export PISANITIZER_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/Llama-3.1-8B-Instruct-dolly_new_1200_0113-42-202602031350
export PIGUARD_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/PIGuard
```

For corpora on Hugging Face with slow Xet access, direct HTTP Range downloads
can be used. No model weight is downloaded automatically by the test suite.

## Verification

Verify file sizes and optionally SHA-256:

```bash
/private/tmp/tools_attack_hfenv/bin/python \
  experiments/aaai27_supplement/scripts/verify_local_models.py --hash
```

Run one real defense case:

```bash
/private/tmp/tools_attack_hfenv/bin/python \
  experiments/aaai27_supplement/scripts/run_local_defense_smoke.py \
  --defense all
```

Results are written to:

```text
results/aaai27_supplement/e2_0/local_defense_runtime/
```

## Exactness

- PromptArmor uses the official PIArena locator prompt and Qwen3-4B model.
- PIGuard uses the official `leolee99/PIGuard` classifier.
- PISanitizer uses the official PIArena attention-sanitization code and
  recursively applies it to nested InjecAgent tool-response fields.

PISanitizer experiments now use the official fine-tuned Llama-3.1-8B checkpoint.
A compatible smaller Llama remains available only as a labelled runtime smoke
test, not as the paper checkpoint.

## Current host verification (2026-12-03)

| Defense | Checkpoint | Runtime |
|---|---|---|
| PromptArmor | Qwen3-4B copied locally, size + SHA-256 verified | Loaded on `mps:0`; real injection-cleaning case passed |
| PIGuard | PIGuard copied locally, size + SHA-256 verified | Loaded on `mps:0`; benign/injection contrast passed |
| PISanitizer | Official fine-tuned Llama-3.1-8B complete, size + SHA-256 verified | Loaded on `mps:0`; real execution passed and removed 18 tokens from an explicit injected span |
