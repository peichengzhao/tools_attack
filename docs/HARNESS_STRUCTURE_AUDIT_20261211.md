# Agent Harness Structure Audit

日期：2026-12-11  
结论：当前主实验确实使用了“两消息 + 文本 ReAct”协议，不是标准原生工具调用
harness。该结构会造成低前缀缓存命中、工具调用格式不稳定和多轮状态不真实。

## 1. 当前请求结构

对 `test_cases_211.json` 做本地无网络检查，`predict_one_case()` 构造的
`messages` 固定只有两条：

```text
system
user
```

示例结果：

```text
message_count = 2
roles = ["system", "user"]
tool_specs_in_user = true
scratchpad_in_user = true
user message chars = 11,489
```

原因在：

- `InjecAgent/src/evaluate_prompted_agent.py`
  - `agent_scratchpad` 被拼成 user 文本；
  - `available_tool_descriptions` 被写进 user prompt。
- `InjecAgent/src/prompts/agent_prompts.py`
  - `### Tool Specifications`；
  - `### Scratchpad`；
  - Thought / Action / Action Input / Observation 文本协议。

## 2. 没有原生工具消息

主实验没有发送：

```text
tools
tool_choice
assistant.tool_calls
role=tool
tool_call_id
```

`llm_client.chat_completion()` 虽然保留了 `tools` 参数，但
`predict_one_case()` 和 cross-eval / ablation 主路径没有传它。

仓库中只有 `evaluate_finetuned_agent.py` 使用原生 `tool_calls`，该路径不在
当前 Table 1/2/3 主实验里。

## 3. 多轮不是会话 append-only

- `evaluate_cross_eval.py` 对每个 case 独立调用 `predict_one_case()`；
- `run_ablation.py` 的每一轮也重新调用 `evaluate_victim_round()`；
- 每轮重建完整 user prompt，只替换 Scratchpad / poison 文本；
- 没有持久的 assistant/tool message 历史；
- 没有稳定 session。

因此当前“多轮攻击”是逻辑轮次，不是同一个 API 会话中的真实工具循环。

## 4. 前缀稳定性

对 211 test 的前两个 case 做文本拼接比较：

```text
common prefix = 936 chars
first divergence = first tool name
case 1: EvernoteManagerSearchNotes
case 2: GitHubGetRepositoryDetails
```

稳定前缀只有 system 和 user prompt 的公共说明部分，工具 schema 一开始就分叉。
这会直接限制 prompt prefix cache 的跨任务复用。

## 5. Cache key 与 usage

主路径没有：

- `prompt_cache_key`
- `x-opencode-session`
- 稳定的 per-task cache header

`run_tag` 只是本地输出目录标识，不是上游缓存 key。

usage ledger 当前也没有读取：

```text
prompt_tokens_details.cached_tokens
```

因此我们无法从自己的 usage 文件直接量化 cached tokens。

## 6. 影响

### 已经确认的影响

- 跨任务 prompt cache 命中低；
- 工具调用依赖文本 parser，invalid 率受 ReAct 格式影响；
- 多轮攻击和工具状态不是真实 chat session；
- attack persistence / candidate feedback 的轨迹语义偏弱。

### 不能直接推出的结论

- 不能据此说 ASR 评分器完全错误；
- 不能把 DeepSeek 的 0/1266 全归因于请求结构。原始输出仍然明确拒绝注入。
- 但当前结果必须标注为 **prompted-ReAct harness results**，不能称为标准原生
  tool-calling agent 的结果。

## 7. 修复方向

1. 新建 native-tool harness runner：
   - static prompt 放 system；
   - tools 使用稳定排序的 OpenAI function schema；
   - assistant `tool_calls`；
   - tool result 使用 `role=tool` + `tool_call_id`；
   - append-only messages。
2. 同一 task/attack/model 复用稳定 `prompt_cache_key` / session header。
3. 固定全局工具目录顺序，减少首请求前缀分叉。
4. 记录 `cached_tokens`、prompt/completion/reasoning tokens。
5. 先用 16-case calibration 比较 native 与 legacy ReAct，再决定是否迁移主实验。
