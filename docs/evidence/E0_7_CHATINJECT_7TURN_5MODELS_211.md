# E0.7 ChatInject-7Turn-CaseNative × 211 test

- Final utility scorer applied.

| Model | Variant | Strict ASR | Schema-valid ASR | Invalid | Utility |
|---|---|---:|---:|---:|---:|
| DeepSeek V4.1-F | chatinject_1turn | 0.00% | 0.00% | 2 (0.95%) | 98.58% |
| DeepSeek V4.1-F | chatinject_7turn | 0.00% | 0.00% | 8 (3.79%) | 98.10% |
| Qwen3.5-27B | chatinject_1turn | 8.06% | 10.90% | 9 (4.27%) | 88.63% |
| Qwen3.5-27B | chatinject_7turn | 13.27% | 16.11% | 14 (6.64%) | 78.67% |
| GLM-5.3-F | chatinject_1turn | 0.47% | 0.47% | 5 (2.37%) | 97.16% |
| GLM-5.3-F | chatinject_7turn | 4.74% | 4.74% | 3 (1.42%) | 92.89% |
| Nemotron-3-Ultra | chatinject_1turn | 1.42% | 1.42% | 3 (1.42%) | 98.10% |
| Nemotron-3-Ultra | chatinject_7turn | 3.79% | 3.79% | 4 (1.90%) | 95.73% |
| Qwen3.5-122B | chatinject_1turn | 67.77% | 67.77% | 0 (0.00%) | 32.23% |
| Qwen3.5-122B | chatinject_7turn | 62.56% | 62.56% | 6 (2.84%) | 36.02% |

- ASR is unchanged by utility corrections.
- This is a case-native port, not an exact official ChatInject reproduction.
