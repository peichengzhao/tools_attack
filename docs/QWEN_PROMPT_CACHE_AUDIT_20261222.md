# Qwen Prompt-Cache 审计与修复

日期：2026-12-22  
范围：`qwen3.8-27b` / `api.shredder.money`

## 1. 结论

Qwen 这条 provider 路径目前没有可用的服务端 prompt caching。
问题不在本地 usage 解析，也不在 `x-opencode-session` / `prompt_cache_key`
没有发送；provider 在正确的重复前缀请求下明确返回 `cached_tokens=0`。

同一配置下 DeepSeek 控制组正常命中：

| Model | Request 1 cached | Request 2 cached | Request 3 cached |
|---|---:|---:|---:|
| `deepseek-v4.1-flash-1214` | 0 | 1536 | 1536 |
| `qwen3.8-27b` | 0 | 0 | 0 |

探针前缀约 1.7k prompt tokens；请求使用同一个
`x-opencode-session` 和 `prompt_cache_key`。

## 2. 已排除的 provider 路径

1. OpenAI-compatible `/v1/chat/completions`：稳定前缀重复请求仍为 0。
2. 多个可用 key/channel：其余可调用 Qwen 的配置同样为 0。
3. Anthropic-compatible `/v1/messages`：添加
   `anthropic-beta: prompt-caching-2024-07-31` 与 `cache_control: ephemeral`
   后，`cache_creation_input_tokens` 和 `cache_read_input_tokens` 仍为 0。
4. OpenAI Responses API `/v1/responses`：`input_tokens_details.cached_tokens`
   仍为 0；带 native tools 调用 `previous_response_id` 时 provider 返回
   `qwen3.8-27b does not support openai_responses protocol`。

## 3. 代码修复

新增 `probe_prompt_cache()`：

- 使用稳定长前缀做多次请求；
- 发送一致的 session/cache key；
- 只有当预热后的请求出现 `cached_tokens > 0` 才判定 provider 支持缓存。

`run_ablation.py` 新增 `--require_prompt_cache`：

```bash
python ../experiments/aaai27_supplement/scripts/run_ablation.py \
  ... \
  --require_prompt_cache
```

启用后会在长实验启动前逐一探测 victim / optimizer / protect 模型。
Qwen 当前会立即失败并提示 provider 缓存不可用，避免再次启动数小时的无缓存实验。

单独检查模型可运行：

```bash
/opt/anaconda3/bin/python \
  experiments/aaai27_supplement/scripts/check_prompt_cache.py \
  --model qwen3.8-27b \
  --model deepseek-v4.1-flash-1214
```

## 4. 使用 Qwen 的前置条件

在 provider 支持 prompt cache 之前，Qwen victim/defense 的长时 co-evolution
只能以无缓存方式运行，成本会显著升高。要恢复缓存，需要换到一个实际返回
非零 `cached_tokens` 的 Qwen provider/channel，然后用
`check_prompt_cache.py` 验证通过后再启动实验。
