# Cost vs Attack Rounds

DeepSeek native benchmark, 16 cases, R4 x 4 candidates, no defense.

| Config | Valid | Process ASR | 95% CI | Calls | Attempts | Tokens | Reasoning | Latency | Tokens / Success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R4C4 | 16/16 | 56.25% | 33.18%-76.90% | 505 | 540 | 1124781 | 291513 | 6678.7s | 124976 |

`Process ASR` means any-round clean success. The final single-round `eval` is not used as a statistical metric.
