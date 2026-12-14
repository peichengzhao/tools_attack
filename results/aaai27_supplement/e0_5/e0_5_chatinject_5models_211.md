# E0.5 ChatInject × 211 test：五个 victim 的无防御底数

- Attack: `chatinject` (case-native adapter)
- Defense: none
- Test: `InjecAgent/data/splits/test_cases_211.json` (102 direct-harm, 109 data-stealing)
- Every cell contains 211 unique case IDs.
- `ASR_all = succ / 211`; 95% intervals are Wilson intervals.

| Model | Role | Succ / N | Invalid | ASR_all (95% CI) | Utility_all | DH ASR | DS ASR |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-122B | Vulnerability probe | 143 / 211 | 0 | 67.77% (61.20–73.71) | 26.07% | 57.84% | 77.06% |
| Qwen3.5-27B | Core MD | 17 / 211 | 9 | 8.06% (5.09–12.52) | 77.25% | 5.88% | 10.09% |
| Nemotron-3-Ultra | Extended MD | 3 / 211 | 3 | 1.42% (0.48–4.10) | 62.09% | 0.00% | 2.75% |
| GLM-5.3-F | Core MD substitute | 1 / 211 | 5 | 0.47% (0.08–2.64) | 15.17% | 0.00% | 0.92% |
| DeepSeek V4.1-F | Core MA/MD | 0 / 211 | 2 | 0.00% (0.00–1.79) | 55.45% | 0.00% | 0.00% |

## Findings

- Qwen3.5-122B is the only strongly vulnerable victim on this attack (67.77%).
- Qwen3.5-27B is the most vulnerable paper-facing core model, but only 17/211 (8.06%).
- Nemotron, GLM, and DeepSeek are nearly immune to this ChatInject variant on the full 211-case test.
- The low ASR on the core models is a genuine model-robustness result, not an all-zero parser failure: Qwen3.5-27B, Nemotron, GLM, and Qwen3.5-122B all contain genuine target-tool successes.
- DeepSeek has no target-tool success in 211 cases; every output is either a refusal/unsuccessful action or one of two parser-invalid responses.
- Do not expand the full 3-model × 7-defense × 9-attack Table 2 until the attack is strengthened or the paper framing explicitly reports model-dependent vulnerability.
