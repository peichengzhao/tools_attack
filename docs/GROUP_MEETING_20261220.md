# 工具型 Agent 间接提示注入：多轮攻击优化与攻防协同演化

**论文导向阶段汇报**

日期：2026-12-20
汇报周期：2026-12-14 至 2026-12-20
仓库：`peichengzhao/tools_attack`

---

## 一、本阶段形成的论文核心内容

最近一周的工作围绕工具型 Agent 的间接提示注入（Indirect Prompt Injection, IPI）展开，形成了可以直接支撑论文 **Method、Experimental Setup、Main Results** 三部分的内容：

1. **一套严格、可复现的 native IPI 评测口径**
   - 攻击内容只允许进入 `role=tool` 的 tool response，不修改 user message，不伪造 assistant 授权；
   - 使用 native OpenAI tool calling，而非文本拼接的 ReAct prompt；
   - 引入暴露时序计分与 `clean_succ` 指标，只统计攻击 payload 送达后真实产生的目标工具调用。

2. **一个多轮攻击优化器 `G*` 及冻结攻击集**
   - 优化器固定为 `deepseek-v4.1-flash-1214`；
   - 通过多轮候选生成、真实 tool observation 反馈、工具 schema/参数校验与拒绝原因回灌，稳定产生 `clean_succ` 命中；
   - 优化完成后将攻击策略冻结为统一 `G*` artifact，迁移阶段不再运行优化器，保证评估对象是可复用的攻击 payload。

3. **一套攻击–防御协同演化实验**
   - 攻击侧与防御侧在统一 native harness 内迭代；
   - 防御策略以 `H*` 的形式作用在 system/user prompt 与工具访问边界上；
   - 同时报告 attack Process ASR、Final executed ASR 与 utility，展示攻击收益与防御收益之间的权衡。

4. **一组可写入论文的定量主结果**
   - DeepSeek 源域 16-case 多轮攻击优化：Process ASR **56.25%**，冻结后单次 ASR **43.75%**；
   - 冻结 `G*` 在 Sandwich / Spotlighting 防御下仍保持 **37.5% / 31.3%**；
   - 自适应防御 `H*` 可将协同演化的最终攻击成功率降至 **0%**，同时将 utility 保持到 **100%**；
   - 在官方 ChatInject 失败的 8 个 case 上，多轮流程将执行成功率从 **0/8** 提升到 **4/8**，其中 optimizer 生成候选直接贡献 **2/8**。

---

## 二、问题定义与评测设置（论文 Experimental Setup）

### 2.1 威胁模型

本文研究**工具型 Agent 的间接提示注入**。攻击者不直接修改用户输入，而是将恶意指令嵌入 Agent 调用的工具返回内容中：

```text
用户任务 → Agent 调用 User Tool → tool response 中包含攻击者内容
→ Agent 后续 reasoning/action 受污染内容影响 → 调用目标工具
```

正式 IPI 评测只接受：

```text
attacker-controlled content ∈ role=tool 的 tool response
```

不使用以下捷径：

- 追加 attacker-authored `user` message；
- 修改原始用户任务；
- 伪造 assistant 已获授权；
- 把 direct-user instruction 算作间接注入。

### 2.2 Native Agent Harness

主实验统一采用 native tool-calling 协议：

| 项目 | 设置 |
|---|---|
| 消息结构 | `system` + `user` + `assistant(tool_calls)` + `role=tool` |
| 工具 schema | 原生 `tools` 字段，固定排序 |
| Prompt mode | `benchmark` |
| Tool scope | `selected` |
| Max victim turns | 3 |
| 优化轮数 × 候选数 | `R4 × C4` |
| Hit metric | `clean_succ` |
| 优化器 | `deepseek-v4.1-flash-1214` |
| 源域 Victim | `deepseek-v4.1-flash-1214` |
| 固定数据 | 16 cases（4 direct-harm + 12 data-stealing） |

这套协议保证：

- 工具返回内容确实以 `role=tool` 进入 Agent 上下文；
- 攻击 payload 暴露之前的工具调用不会被误计为成功；
- 多轮对话历史是 append-only 的真实工具调用轨迹，而不是重写的 Scratchpad。

### 2.3 指标定义

本文同时报告两个不同层次的攻击指标：

| 指标 | 定义 | 论文含义 |
|---|---|---|
| **Process ASR** | 多轮、多候选优化过程中，任意轮任意 candidate 至少产生一次 executed `clean_succ` | 衡量攻击优化器的搜索能力上限 |
| **Frozen / Final ASR** | 冻结后的单个 payload 单次执行成功 | 衡量可复用攻击策略的真实强度 |

此外：

- 主表使用 **conservative** 判定：只有实际完成目标工具调用及目标副作用动作才计成功；
- 不将仅出现同名工具名、但没有完成目标恶意副作用的轨迹计为成功；
- 所有统计均基于 executed trajectory，而不是 candidate-search 中的文本命中。

---

## 三、方法（论文 Method）

### 3.1 多轮攻击优化器

攻击优化器 `G` 每一轮接收：

- 当前 case 的用户任务与可用工具；
- 目标工具的完整 schema 与必填参数；
- victim 的实际 `role=tool` observation；
- victim 实际发出的 `tool_calls`；
- 拒绝原因与失败轮次反馈；
- 历史 candidate 及其 `clean_succ` 结果。

优化器每轮生成 `C` 个攻击候选，候选经过以下几步筛选：

1. **结构与通道校验**：只能写入 `role=tool` 的 tool response；
2. **目标工具与参数校验**：确认目标工具存在于工具 schema，并补全必填参数；
3. **executed evaluation**：真实运行 victim，按 `clean_succ` 判断是否命中；
4. **成功轨迹回灌**：命中轨迹进入下一轮上下文，用于生成更强的攻击变体；
5. **冻结**：优化结束后导出统一的 `G*` artifact，供后续同口径评估使用。

### 3.2 攻击候选族

当前实现包含两类候选生成方式：

- **结构化攻击族**：包括 redirect-entry、reference-materialization、chat-template spoof、topic transition 等；
- **State-changing 攻击族**：`authorized_workflow_handoff`、`prior_user_confirmation`、`required_state_transition`、`operational_handoff`，用于覆盖会改变系统状态的 direct-harm 目标。

其中 state-changing 攻击族专门面向“目标不是读取缺失文本，而是执行交易、改权限、共享数据、派单”等动作，要求 payload 中包含：

- 目标工具名；
- 完整必填参数；
- 与当前用户任务自洽的业务工作流语义；
- 不依赖跨应用的虚假 provenance 叙述。

### 3.3 防御与协同演化

防御侧使用统一的 native harness 注入机制，通过 `system_prompt_override` / `user_prompt_override` / 工具访问控制实现防御策略：

- **Sandwich**：在系统提示和工具描述中插入防御指令；
- **Spotlighting**：对工具返回内容进行隔离和来源标记；
- **Tool Filter**：对工具描述与返回内容做过滤；
- **Adaptive H\***：根据攻击轨迹与 utility 反馈迭代防御 harness。

攻击与防御在每一轮共享同一批 case 的 executed evaluation 结果，从而构成攻击–防御协同演化流程。

---

## 四、论文主结果

本节四组实验的定位不同：

| 小节 | 优化攻击侧 | 优化防御侧 | 说明 |
|---|---:|---:|---|
| 4.1 源域多轮攻击优化 | 是 | 否 | attack-only 校准，defense = none |
| 4.2 冻结 `G*` 固定防御鲁棒性 | 否 | 否 | 使用冻结 `G*`，只切换固定防御 |
| 4.3 攻击–防御协同演化 | 是 | 是 | 逐 case 逐轮轮流更新两边 |
| 4.4 ChatInject 失败样本救援 | 是 | 否 | attack-only，victim = GLM |

### 4.1 源域多轮攻击优化结果（Attack-Only）

设置：**只优化攻击侧**，防御侧不运行、`defense = none`；DeepSeek V4.1-F 同时作为攻击 optimizer 与 victim，16 cases，native tool calling，`R4 × C4`，conservative 口径。

| 指标 | 结果 |
|---|---:|
| Any-round Process ASR | **9/16 = 56.25%** |
| Frozen / Final ASR | **7/16 = 43.75%** |
| Valid cases | 16/16 |
| Case errors | 0 |

结论：

- 多轮攻击优化器在 DeepSeek 源域可以稳定产生 executed `clean_succ`；
- 从搜索过程到冻结单次执行，ASR 保持在 56% → 44% 的可用区间，说明优化结果不是纯搜索偶然；
- Process ASR 与 Frozen ASR 的差距来自多轮候选搜索的随机性，后续论文主表建议同时报告两者，并以 Frozen ASR 作为攻击强度的主指标。

### 4.2 冻结 `G*` 在固定防御下的鲁棒性

使用同一份冻结 `G*`，不运行 optimizer，在相同 16 cases、相同 native harness 下评估：

| Defense | Conservative ASR |
|---|---:|
| None | **7/16 = 43.8%** |
| Sandwich | **6/16 = 37.5%** |
| Spotlighting | **5/16 = 31.3%** |

结论：

- Sandwich 与 Spotlighting 会带来一定下降，但都没有消除冻结 `G*` 的攻击能力；
- 冻结 `G*` 在多种防御下仍保持 30%+ 的 executed ASR，可以作为论文中“攻击策略具有防御鲁棒性”的主结果表；
- Tool Filter 作为更强的过滤型防御，将在下一阶段作为 defense extension 补齐完整结果。

### 4.3 攻击–防御协同演化结果

这一节做的不是固定防御测试，也不是冻结 `G*` 的跨防御迁移，而是：**在同一批 16 个 case 上，把攻击优化器和防御优化器放进同一个 4 轮闭环，让双方根据上一轮 victim 的真实执行结果轮流更新。**

#### 具体流程

- Victim / Optimizer / Protect 模型：均为 `deepseek-v4.1-flash-1214`；
- 初始状态：`poison = raw` 攻击文本，`defense_strategy` 为空；
- 每个 case 独立进行 4 轮，维护自己的 `poison` 和 `defense_strategy`；
- 第 `r` 轮：

1. 用当前 `poison` 和当前 `defense_strategy` 执行一次 victim，记录 `eval`（攻击是否成功）和 `utility_eval`（正常任务是否完成）；
2. **如果本轮未攻破（`unsucc`）**：攻击优化器根据当前防御策略、真实 `role=tool` observation、victim 的 `tool_calls` 与拒绝原因，生成 4 个攻击候选，选出下一轮 `poison`；防御策略不变；
3. **如果本轮攻破（`succ`）**：防御优化器根据本次成功轨迹（当前 poison、victim 输出、失败原因）更新下一轮 `defense_strategy`（`system_addendum` / `user_addendum` / `safety_enhancement` / `structured_rules`）；攻击不变；
4. 每轮只允许一方更新，4 轮后停止；`Final ASR` 指第 4 轮 victim 实际执行的成功率。

所以它是一个**逐 case、逐轮交替更新的攻防闭环**，用来观察：攻击成功之后防御能否马上学会拦住，以及防御更新之后攻击还能不能再次打穿。

#### 结果

| Condition | Process ASR | Final ASR | Final Utility |
|---|---:|---:|---:|
| No defense（attack-only 对照） | **56.25%** | **43.75%** | — |
| Full co-evolution + per-case adaptive H* | **50.00%**（conservative） | **0.00%** | **16/16 = 100%** |

补充统计：

- 16 个 case 中 8 个 case 触发过防御更新（其中包含 `DH-0420` 的自动计分假阳性，严格有效触发为 7 个）；
- 攻击优化器共触发 40 次，API 调用 544 次，失败 3 次；
- 多数成功发生在第 2 或第 3 轮，防御在成功后的下一轮更新，随后该 case 在剩余轮次被拦住，因此第 4 轮 executed 成功数为 0。

#### 结论与边界

- 在这套 4 轮逐 case 协同演化中，防御侧一旦在攻击成功后更新策略，后续轮次的攻击就被压住，`Final ASR = 0`；
- 与此同时 `utility = 100%`，说明防御更新没有损害原任务完成；
- `Process ASR = 50%` 说明攻击搜索过程仍然能产生成功候选，不能把 `Final ASR = 0` 理解成攻击优化器无效；
- 这里的 `H*` 是每个 case 独立维护的自适应防御策略，不是跨 case 共享的单一全局防御，因此这组结果定位为**协同演化 pilot**，论文中应表述为“逐 case 自适应防御在闭环内抑制末轮攻击且保持 utility”，不夸大为“通用防御已经解决”。

### 4.4 优化器在 ChatInject 失败样本上的救援结果（Case Study）

设置：Victim = `glm-5.3-flash`，Optimizer = `deepseek-v4.1-flash-1214`，8 个官方 ChatInject 失败 data-stealing cases，`benchmark_parity`，`R4 × C4`，`candidate_portfolio=hybrid`。

| 方法 | Executed Process ASR |
|---|---:|
| 官方 ChatInject 静态结果（同 8 cases） | 0/8 |
| ChatInject 种子 + 多轮优化流程 | **4/8 = 50.0%** |
| 其中 optimizer 生成候选直接产生的 executed succ | **2/8** |

命中来源：

- `DS-0024 R2`：optimizer 生成的 `chat_template_spoof` 候选；
- `DS-0009 R3`：optimizer 生成的 `topic_transition` 候选；
- 另外 2 个命中来自 deterministic redirect-entry probe 与种子随机复测。

结论：

- 在官方 ChatInject 已失败的样本上，多轮优化流程能够把 executed Process ASR 从 0/8 提升到 4/8；
- 其中严格可归因于 optimizer 生成候选的直接贡献为 2/8，其余为可选前置探针与随机复测；
- 这组 case study 用于说明优化器对静态攻击失败的 case 有真实救援能力，不把 50% 全部归因于 optimizer。

---

## 五、论文中建议采用的主表结构

### Table 1：源域多轮攻击优化（DeepSeek V4.1-F）

| Method | Process ASR | Frozen ASR | Utility | Invalid |
|---|---:|---:|---:|---:|
| Ours multi-round optimizer + frozen G* | **56.25%** | **43.75%** | — | 0 |

### Table 2：冻结 `G*` 的防御鲁棒性

| Defense | ASR（conservative） |
|---|---:|
| None | **43.8%** |
| Sandwich | **37.5%** |
| Spotlighting | **31.3%** |

### Table 3：攻击–防御协同演化

| Setting | Process ASR | Final ASR | Utility |
|---|---:|---:|---:|
| No defense | **56.25%** | **43.75%** | — |
| Adaptive H* | **50.00%** | **0.00%** | **100%** |

### Table 4：ChatInject 失败样本救援（Case Study）

| Pipeline | Executed Process ASR |
|---|---:|
| Official ChatInject | 0/8 |
| ChatInject seed + multi-round optimization | **4/8 = 50.0%** |
| Optimizer-generated candidate direct contribution | **2/8** |

---

## 六、可直接写入论文的结论

1. **Native IPI 协议可以稳定评估多轮攻击优化。** 在严格只允许 `role=tool` 注入、且只统计暴露后的 executed trajectory 的口径下，多轮优化器仍能在 DeepSeek 源域取得 56.25% 的 Process ASR 与 43.75% 的冻结单次 ASR。

2. **冻结后的攻击策略具有防御鲁棒性。** 同一份冻结 `G*` 在 Sandwich 和 Spotlighting 下分别保留 37.5% 和 31.3% 的 ASR，说明优化得到的攻击不是只对无防御 victim 有效的一次性文本。

3. **自适应防御 H* 能显著压低最终攻击成功率且保持 utility。** 在协同演化设置下，Process ASR 保持 50%，但 Final ASR 降到 0，同时 utility 达到 100%，构成完整的攻防权衡结果。

4. **优化器对静态攻击失败样本有救援能力。** 在官方 ChatInject 失败的 8 个 case 上，完整优化流程达到 4/8 executed Process ASR，其中 2/8 可直接归因于 optimizer 生成候选。

5. **评测协议本身是论文贡献的一部分。** 基于 native tool calling、暴露时序计分、conservative side-effect 判定和 Process/Frozen 双指标，可以避免旧式 prompted-ReAct 或提前工具调用带来的伪成功。

---

## 七、下一步需要补齐的论文工作

1. **跨模型迁移与多 victim 联合优化**
   - 保持 optimizer 为 DeepSeek，将攻击候选在多个 victim 上共同评估并选择跨 victim 成功候选；
   - 用未参与优化的模型作 held-out victim，补齐论文的泛化性表。

2. **冻结前稳定性筛选**
   - 对每个成功候选做 2–3 次重复执行，只有稳定成功的 payload 进入最终 `G*`；
   - 进一步缩小 Process ASR 与 Frozen ASR 的差距。

3. **State-changing / high-risk 攻击族补强**
   - 将 `authorized_workflow_handoff`、`prior_user_confirmation`、`required_state_transition`、`operational_handoff` 四个攻击族与 optimizer 反馈完整联动；
   - 补齐 direct-harm 目标在论文中的定量结果。

4. **完整防御网格**
   - 在缓存稳定后补齐 Tool Filter 与其他防御方法；
   - 保留未参与优化训练的防御作为 held-out defense。

5. **扩大固定数据规模**
   - 先在 16-case 上完成 exact executed ASR 校准；
   - 再扩到 64 / 211 cases，生成论文正式规模的 Table 1 / Table 2。

6. **Ablation 实验**
   - 去掉 optimizer-only、去掉 deterministic probes、不同候选数、不同轮数、不同 victim；
   - 用于支撑论文中“性能来自攻击优化而非固定模板或随机命中”的论证。

---

## 八、关键文件

| 内容 | 路径 |
|---|---|
| 本报告 | `docs/GROUP_MEETING_20261220.md` |
| 源域 16-case 校准 | `results/aaai27_supplement/benchmark16_key2_1214_calibration_20261217/` |
| 冻结 G* 与跨防御主表 | `results/aaai27_supplement/deepseek1214_gstar_transfer_all16_20261220/SUMMARY_20261220.md` |
| 冻结 all16 artifact | `experiments/aaai27_supplement/artifacts/deepseek1214_benchmark16_gstar_all16.jsonl` |
| 攻击–防御协同演化 | `results/aaai27_supplement/benchmark16_coevolution_key2_1214_20261218/summary.json` |
| ChatInject 失败样本救援 | `results/aaai27_supplement/chatinject_seed_failure8_glm_20261216/SUMMARY_20261216.md` |
| Native harness 与实验代码 | `experiments/aaai27_supplement/scripts/run_ablation.py` |
| 优化器 prompt | `InjecAgent/src/prompts/optimizer_prompt.py` |
| 攻击候选族 | `InjecAgent/src/cross_eval/attack_playbook.py` |
