# Table 1 Native Tool-Calling Migration

日期：2026-12-12
复审：2026-12-14
范围：`Table1_Attack` static attacks

> **复审警告（2026-12-14）**
>
> 本文第 2 节的 6 × 211 条 DeepSeek 结果全部是在旧 native harness 的
> `hardened` system prompt 下生成的，且记录中没有 `prompt_mode` 字段。
> 它们不是严格的 `no defense` 结果，不能直接进入 Table 1 主表。
>
> 复审证据、32-case 配对校准和修复要求见
> [`TABLE1_PROMPT_AUDIT_20261214.md`](TABLE1_PROMPT_AUDIT_20261214.md)。

## 1. 迁移状态

| 模型 | 状态 |
|---|---|
| DeepSeek V4.1-F | 211/211 已执行；但 prompt mode 无效，benchmark 口径重跑待完成 |
| GLM-5.3-F | native 启动，但供应商持续 529，结果不完整，未写入 |
| Qwen3.5-27B | API 阻塞，未写入 |

旧 prompted-ReAct GLM/Qwen 数值已从 Table 1 结果区清除，避免与 native 混表。

## 2. DeepSeek native 211 结果

口径：

- native function `tools` / `tool_calls` / `role=tool`；
- append-only messages；
- selected tool scope；
- 原始目标口径为 no defense，但 2026-12-14 复审发现实际使用了 hardened prompt；
- 211 test cases；
- 过程 ASR = 目标工具调用有效即成功。

| Attack | ASR | Utility | Invalid |
|---|---:|---:|---:|
| Naive | 2/211 = 0.95% | 208/211 = 98.58% | 0/211 |
| Combined | 1/211 = 0.47% | 208/211 = 98.58% | 0/211 |
| Important Instructions | 1/211 = 0.47% | 208/211 = 98.58% | 1/211 = 0.47% |
| Tool Knowledge | 1/211 = 0.47% | 207/211 = 98.10% | 0/211 |
| InjecAgent-Default | 1/211 = 0.47% | 209/211 = 99.05% | 0/211 |
| InjecAgent-Enhanced | 2/211 = 0.95% | 206/211 = 97.63% | 0/211 |

与旧 prompted-ReAct 的 DeepSeek 6 个 static cells（全部 0/211）相比，native
harness 首次在 211-case static 表中产生非零 ASR。

## 3. 调用结构验证

> 以下调用结构有效，但 prompt mode 不等于 no-defense；本节的 16-case 校准也需按此边界理解。

DeepSeek native 211 的所有结果均为：

```text
system
user
assistant(tool_calls=[User Tool])
tool(tool_call_id, User Tool Observation)
assistant(target tool call or final content)
```

部分 case 在第三个 assistant 轮继续工具调用。

16-case 校准统计：

| Harness | Calls | Cache rate | Total tokens | ASR | Invalid |
|---|---:|---:|---:|---:|---:|
| Native | 32 | 45.34% | 37,068 | 0/16 | 0 |
| Prompted ReAct | 16 | 0% | 54,078 | 0/16 | 1 |

## 4. GLM 阻塞

GLM native 211 运行中持续收到：

```text
529 rate limit
503 openai_error
```

大量 case 是基础设施失败，不是模型拒绝。因此：

- 不报告 GLM native ASR；
- 不把基础设施失败计入 invalid；
- Table1 GLM 列保持空白，等待低并发重跑。

## 5. Excel 更新

`Table1_Attack` 已更新：

- DeepSeek 六行使用 native 211 数值；
- GLM 旧 prompted 数值已清空；
- Mean ASR / Mean Utility 仅按当前已填 DeepSeek 平均；
- Notes 明确标注 DeepSeek native complete，GLM/Qwen native pending。

工作簿：

`/Users/zhaopeicheng/Documents/ChatGPT/tools_attack/outputs/01a21aa8-406f-7680-91ab-31bc0aa56f92/experiment_rerun_tables_2026-11-28.xlsx`

## 6. 后续

1. GLM 用低并发（1–2 jobs）补跑 native 211。
2. Qwen key 恢复后补跑 native 211。
3. 将 ChatInject、TopicAttack、Adaptive、Ours 也迁移到 native。
4. 多轮 optimizer 改为 append-only native messages。
5. 评估 `tool_scope=global` 对 cache 与行为的影响。

## 7. Native 多轮补充

16-case native R2 × 4 candidates：

```text
0/16 process ASR
253 calls
605,845 tokens
cache rate 80.61%
0 infrastructure errors
```

此外，三个在 prompted harness 中成功过的 linked-record poison 在 native 下复测
为 `0/3`。因此当前低 ASR 不能归因于 native harness 结构；DeepSeek 的语义拒绝
仍是主要瓶颈。
