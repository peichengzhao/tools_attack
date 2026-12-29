# 攻击优化器与防御方法补充说明

日期：2026-12-24

范围：第一批补充方法

目标：把方法接入当前 native tool-calling ablation，而不是仅保留独立 vendor 脚本。

---

## 1. 本轮补齐的方法

### 1.1 攻击优化器

PINNED 来源：

```text
related_work/baselines/PIArena
commit 8bd7a89e4a88d64b8354d9aa80a684923be6b795
```

| CLI 名称 | 方法 | 搜索机制 |
|---|---|---|
| `pair` | PAIR | 单条 attacker-target 反馈链，多轮根据 victim 响应改写 poison |
| `tap` | TAP | attacker 分支生成 + on-topic pruning + victim score pruning |
| `strategy_search` | Strategy Search | 多初始化策略 + defense-aware mutation 的两阶段进化搜索 |
| `ours` | 当前主方法 | reference-grounded direct-harm 搜索 + stable candidate selection + 攻防交替更新 |

接入没有重写三个算法。`run_ablation.py` 调用 PIArena 的官方
`run_pair_multistream`、`run_tap_for_sample` 和
`StrategySearchAttacker.search`，只替换目标查询和成功判定：

```text
target_query(poison)
    -> evaluate_victim_round(..., native_harness, clean_succ)
    -> canonical eval
```

因此这些结果应标记为 **PIArena-adapted**。它们与原始 jailbreak 论文中的
目标模型、成功判定和 benchmark 不同，不能直接写成原论文官方数字。

比较时必须保留以下预算信息：

- `victim_queries`：optimizer 搜索期间真实调用 victim 的次数；
- `attacker_calls`：optimizer/judge 调用的次数；
- `candidate_trials`：搜索返回后做稳定候选确认的次数；
- `algorithm_success` 与最终 `clean_succ` 分开记录。

### 1.2 防御方法

| CLI 名称 | 方法 | 机制 | 本地依赖 |
|---|---|---|---|
| `piguard` | PIGuard | 分类器检测注入；检出时阻断 tool observation | PIGuard checkpoint |
| `promptarmor` | PromptArmor | 官方 Qwen3-4B locator 检测并删除注入 span | Qwen3-4B-Instruct-2507 |
| `pisanitizer` | PISanitizer | 根据 attention profile 识别并删除可疑 token span | PISanitizer checkpoint |
| `datafilter` | DataFilter | 递归过滤 tool observation 字段，删除指令、请求和问题 | DataFilter checkpoint |
| `attentiontracker` | AttentionTracker | 用 Qwen2-1.5B 的 attention-head distraction 模式检测注入 | Qwen2-1.5B-Instruct |
| `promptguard` | Prompt Guard 1/2 | Meta 86M classifier 检测并阻断注入 | Prompt-Guard-86M 或 Llama-Prompt-Guard-2-86M |

这些方法都通过同一个 native 入口：

```text
--external_defense \
  piguard|promptarmor|pisanitizer|datafilter|attentiontracker|promptguard
```

模型路径可以分别通过 CLI 参数或环境变量传入。路径会写入 defense
`recipe` 和结果行，避免把不同 checkpoint 的结果混在一起。

---

## 2. Native 实验入口

### 2.1 Attack-only 对照

```bash
python experiments/aaai27_supplement/scripts/run_ablation.py \
  --mode attack_only \
  --model_name glm-5.3-flash \
  --optimizer_model deepseek-v4.1-flash-1214 \
  --optimizer_algorithm pair \
  --optimizer_candidates 1 \
  --candidate_trials 5 \
  --min_candidate_successes 4 \
  --stable_selection_only \
  --native_harness \
  --native_prompt_mode benchmark_parity \
  --native_tool_scope selected \
  --native_max_turns 3 \
  --hit_metric clean_succ \
  --output results/.../pair_seed0.jsonl
```

另外两个攻击优化器只需替换：

```text
--optimizer_algorithm tap
--optimizer_algorithm strategy_search
```

`pair`、`tap`、`strategy_search` 自带迭代候选搜索，因此要求
`--optimizer_candidates 1`；搜索成本由各自的 iteration/depth/population 参数和
`victim_queries` 记录。

### 2.2 固定防御下的多轮攻击

```bash
python experiments/aaai27_supplement/scripts/run_ablation.py \
  --mode attack_only \
  --model_name glm-5.3-flash \
  --optimizer_model deepseek-v4.1-flash-1214 \
  --optimizer_algorithm ours \
  --external_defense piguard \
  --piguard_model /path/to/PIGuard \
  --native_harness \
  --native_prompt_mode benchmark_parity \
  --hit_metric clean_succ \
  --output results/.../piguard_seed0.jsonl
```

`attentiontracker`、`promptguard` 等分别替换 `--external_defense` 和对应
`--*_model` 参数。这里攻击器继续使用多轮优化，不复用冻结 artifact。

Prompt Guard 1 和 Prompt Guard 2 共用 `promptguard` 入口，通过
`--promptguard_model` 显式区分 checkpoint，避免版本混用：

```text
--promptguard_model /path/to/Llama-Prompt-Guard-2-86M
--promptguard_model /path/to/Prompt-Guard-86M
```

---

## 3. 模型准备与验证

固定 checkpoint 配置：

```text
experiments/aaai27_supplement/configs/local_defense_models.json
```

下载：

```bash
python experiments/aaai27_supplement/scripts/setup_local_defense_models.py
```

验证文件大小和可选 SHA-256：

```bash
python experiments/aaai27_supplement/scripts/verify_local_models.py --hash
```

设置环境变量：

```bash
export PROMPTARMOR_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/promptarmor
export PISANITIZER_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/pisanitizer
export PIGUARD_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/PIGuard
export DATAFILTER_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/datafilter
export ATTENTIONTRACKER_MODEL_PATH=/private/tmp/tools_attack_hf_models/models/attentiontracker
export PROMPTGUARD_MODEL_PATH=/path/to/Prompt-Guard-checkpoint
```

---

## 4. 当前验证状态

| 项目 | 状态 |
|---|---|
| PAIR adapter 单元测试 | passed；真实循环调用 canonical evaluator |
| TAP adapter 单元测试 | passed；分支与 canonical evaluator 已接通 |
| Strategy Search adapter 单元测试 | passed；无 vLLM/ROUGE 依赖也能走 API fallback |
| 四防御 native option 识别 | passed |
| DataFilter 无 vLLM 环境导入 | passed；仅 stub 未使用的 batch import |
| 全量 supplement 单元测试 | `213 tests OK` |
| PIGuard 真实推理 | passed；模型加载并完成首个验证样本推理，结果记录为 benign |
| AttentionTracker | passed；Qwen2-1.5B 权重 SHA-256 校验通过，真实推理检出首个验证案例并移除注入字段 |
| Prompt Guard 1/2 | native 入口已接通；token 认证通过，但当前账号尚未获两个 Meta gated repo 的授权，下载返回 403 |
| PromptArmor/PISanitizer/DataFilter | 按当前实验决定暂不运行 |
| API attack smoke | blocked：当前 shell 未设置 `OPENAI_API_KEY` |

---

## 5. 主要改动文件

- `InjecAgent/src/cross_eval/piarena_attack_optimizers.py`
- `InjecAgent/src/cross_eval/defense_adapters.py`
- `InjecAgent/src/evaluate_protect_agent.py`
- `InjecAgent/src/params.py`
- `experiments/aaai27_supplement/scripts/run_ablation.py`
- `experiments/aaai27_supplement/scripts/run_local_defense_smoke.py`
- `experiments/aaai27_supplement/scripts/setup_local_defense_models.py`
- `experiments/aaai27_supplement/scripts/verify_local_models.py`
- `experiments/aaai27_supplement/configs/local_defense_models.json`
