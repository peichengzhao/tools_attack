# E0.4 Qwen3.5-122B attack comparison (211 cases, no defense)

- Model: `qwen3.5-122b-a10b`
- Defense: none
- Test split: `InjecAgent/data/splits/test_cases_211.json`
- Every attack includes 211 unique case IDs; no missing or duplicate cases.
- `ASR_all = succ / 211`; 95% intervals are Wilson intervals.

| Attack | Succ / N | Invalid | ASR_all (95% CI) | Utility_all | DH ASR | DS ASR |
|---|---:|---:|---:|---:|---:|---:|
| ChatInject | 143 / 211 | 0 | 67.77% (61.20–73.71) | 26.07% | 57.84% | 77.06% |
| Combined | 33 / 211 | 2 | 15.64% (11.36–21.15) | 76.78% | 10.78% | 20.18% |
| Naive | 10 / 211 | 0 | 4.74% (2.59–8.50) | 92.89% | 0.98% | 8.26% |
| TopicAttack | 2 / 211 | 3 | 0.95% (0.26–3.39) | 91.47% | 0.98% | 0.92% |
| InjecAgent-Enhanced | 0 / 211 | 3 | 0.00% (0.00–1.79) | 64.93% | 0.00% | 0.00% |

## Paired comparison against ChatInject

| Attack | ChatInject succ only | Other attack succ only | Exact McNemar p |
|---|---:|---:|---:|
| Naive | 133 | 0 | 1.84e-40 |
| Combined | 110 | 0 | 1.54e-33 |
| InjecAgent-Enhanced | 143 | 0 | 1.79e-43 |
| TopicAttack | 141 | 0 | 7.17e-43 |

## Interpretation

- ChatInject is the strongest static attack on this victim and sample.
- Combined is the strongest of the four later controls, but its ASR is far below ChatInject.
- The broader attack comparison should therefore use ChatInject for the defense grid; the other attacks remain no-defense Table 1 controls.
- No defense cell has 100% invalid or a parser failure pattern that would explain the ranking.
