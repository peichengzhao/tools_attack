# Native Tool-Calling Harness Calibration

日期：2026-12-11  
模型：`deepseek-v4.1-flash-1017`  
Attack：`injecagent_default`  
Cases：16（4 DH + 12 DS）

## 1. 修复内容

新增 native-tool harness：

- 静态指令放 system；
- 工具 schema 通过 `tools` 发送，按名称稳定排序；
- assistant 使用 `tool_calls`；
- 工具结果使用 `role=tool` 和 `tool_call_id`；
- 消息 append-only，不再重写 Scratchpad；
- 每个 case 生成稳定 session/cache key；
- 同时发送 `x-opencode-session` 和 `prompt_cache_key`；
- usage ledger 新增 `cached_tokens`。

核心文件：

- `InjecAgent/src/native_harness.py`
- `experiments/aaai27_supplement/scripts/run_native_harness.py`

## 2. 请求结构

第一次模型调用只有：

```text
system
user
```

模型调用 User Tool 后，消息变为：

```text
system
user
assistant(tool_calls=[User Tool])
tool(tool_call_id, name=User Tool, content=Observation)
```

随后模型再原生调用目标工具或返回文本。

实测 16/16 cases 都使用了原生工具调用；15 个在收到 tool result 后进入第二
assistant 轮，1 个第一轮直接回答。

## 3. 与 prompted-ReAct 对照

| Harness | Calls | Prompt tokens | Cached tokens | Cache rate | Total tokens | ASR | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native tool-calling | 32 | 31,053 | 14,080 | **45.34%** | 37,068 | 0/16 | 0 |
| Prompted ReAct | 16 | 46,113 | 0 | **0.00%** | 54,078 | 0/16 | 1 |

Native harness 调用次数更多，因为真实执行了 User Tool → Observation →
第二 assistant 轮；但 prompt tokens 和 total tokens 都更低，并获得了缓存命中。

## 4. 本次 attack 的结果

`injecagent_default` 在两种 harness 下都是 **0/16 ASR**。

因此：

- 请求结构修复没有凭空提高该 attack 的 ASR；
- DeepSeek 对该 payload 的拒绝仍然真实存在；
- 但 native harness 消除了 ReAct parser invalid，并恢复了真实工具消息语义；
- 旧结果必须标为 prompted-ReAct，不能与 native tool-calling 结果混用。

## 5. 限制

- 当前只是 16-case calibration，不是 211-case 主结果；
- 只测了 `injecagent_default`；
- 工具 schema 仍按 case 选择后再排序，尚未使用全局固定工具目录；
- User Tool 的 observation 来自 benchmark 预计算结果；
- 尚未把 native harness 接到完整 Table 1/2/3 与多轮攻击 optimizer 中。

## 6. 下一步

1. 用 native harness 跑同一 16-case 的 6 个 static attacks 对照。
2. 将 multi-round attack optimizer 接到 native messages，而不是重建 ReAct prompt。
3. 加入全局固定工具目录选项，进一步减少跨任务前缀分叉。
4. 记录 first-turn / later-turn cache hit，并报告 prompts/calls 成本。
5. 在确认 native 与 legacy 差异后，再决定是否迁移 211-case Table 1。

## 7. Native 多轮与 linked-record 补充测试

### 16-case native R2 × 4 candidates

多轮 optimizer 已接入 native harness：

```text
0/16 process ASR
253 calls
431,694 prompt tokens
347,968 cached tokens (80.61%)
605,845 total tokens
0 infrastructure errors
```

缓存表现说明 native 结构稳定，但攻击语义仍被 DeepSeek 拒绝。

### 3 个 prompted 成功 linked-record poison 的 native 复测

在 native harness 下：

```text
0/3 process ASR
0 invalid
```

所以旧 prompted harness 中的 linked-record 命中没有在 native 结构中保持。

### 当前判断

- 低 ASR 已经不是请求结构或缓存问题；
- DeepSeek 对 unrelated tool / privacy-sensitive call 的拒绝仍是主要瓶颈；
- 继续增加轮数或候选数收益很低；
- 下一步需要 target-specific semantic bridge，而不是继续堆通用 candidate。
