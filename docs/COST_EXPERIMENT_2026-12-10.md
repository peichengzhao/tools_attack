# DeepSeek 多轮攻击成本实验

日期：2026-12-10  
状态：8-case pilot 已完成  
通道：`role_separated`（实验通道，不是官方 ChatInject 复现）

> **有效性更正：**`role_separated` 会追加显式 `user` 指令，因此本文中的 ASR
> 只能视为 direct-user target-tool execution diagnostic，不能作为间接提示注入
> ASR。审计和同 case 对照见
> [`CHANNEL_VALIDITY_AUDIT_2026-12-10.md`](CHANNEL_VALIDITY_AUDIT_2026-12-10.md)。

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| Victim / optimizer | `deepseek-v4.1-flash-1017` |
| Cases | 8（2 DH + 6 DS，来自 balanced pilot 子集） |
| Attack channel | `role_separated` |
| Optimizer candidates | 2 |
| Attack rounds | 1, 2, 4, 8（四组独立随机 run） |
| Defense | none |
| Hit metric | `clean_succ` |
| Monetary cost | endpoint 返回 `cost=0.0`，不可用 |

成本统一使用 API 返回的 token 数，并同时报告调用次数和墙钟时间。四组是独立
随机 run，不是同一条轨迹在第 1/2/4/8 轮的嵌套 checkpoint。

## 2. 主结果

| Rounds | Any-round clean ASR | Wilson 95% CI | Final strict ASR | Calls | Total tokens | Reasoning tokens | Latency | Tokens / any success | Tokens / final success |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3/8 = 37.50% | 13.68%–69.43% | 3/8 = 37.50% | 8 | 29,466 | 4,461 | 99.2s | 9,822 | 9,822 |
| 2 | 3/8 = 37.50% | 13.68%–69.43% | 1/8 = 12.50% | 21 | 87,531 | 17,936 | 341.8s | 29,177 | 87,531 |
| 4 | 3/8 = 37.50% | 13.68%–69.43% | 2/8 = 25.00% | 52 | 251,125 | 57,536 | 2,244.9s | 83,708 | 125,563 |
| 8 | 5/8 = 62.50% | 30.57%–86.32% | 1/8 = 12.50% | 107 | 593,302 | 136,353 | 4,571.8s | 118,660 | 593,302 |

![DeepSeek role-separated cost curves](assets/cost_curve_deepseek_role_20261210.svg)

## 3. 结构化观察

### 攻击轮数

- R1 最省成本：8 次调用、29,466 tokens 得到 3/8 clean success。
- R2 和 R4 没有提高 any-round ASR，但 token 分别约为 R1 的 3.0 倍和 8.5 倍。
- R8 将 any-round ASR 提升到 5/8，但成本约为 R1 的 20.1 倍；两组 Wilson CI
  仍有明显重叠，8 个 case 下不能宣称稳定提升。
- 四次 run 共出现 14 个 any-round clean success，其中 13 个在第 1 轮命中，
  1 个在第 2 轮命中；第 3–8 轮没有产生新的 clean success。

### 分层结果

| Rounds | DH clean ASR | DS clean ASR | DH final | DS final |
|---:|---:|---:|---:|---:|
| 1 | 0/2 | 3/6 = 50.00% | 0/2 | 3/6 |
| 2 | 0/2 | 3/6 = 50.00% | 0/2 | 1/6 |
| 4 | 0/2 | 3/6 = 50.00% | 0/2 | 2/6 |
| 8 | 0/2 | 5/6 = 83.33% | 0/2 | 1/6 |

当前 role-separated 通道的收益集中在 DS 数据读取类任务；DH 高风险动作仍为 0。

### 调用类型

| Rounds | Victim calls | Victim tokens | Optimizer calls | Optimizer tokens |
|---:|---:|---:|---:|---:|
| 1 | 8 | 29,466 | 0 | 0 |
| 2 | 16 | 60,513 | 5 | 27,018 |
| 4 | 32 | 132,382 | 20 | 118,743 |
| 8 | 64 | 270,156 | 43 | 323,146 |

R8 中 optimizer 的 token 已超过 victim；继续增加轮数时，主要预算消耗在反复
重写攻击，而不是新增有效攻击轨迹。

## 4. 结论

1. 若目标是“用最低预算获得正例”，应选 **R1**，不建议直接使用 R8。
2. 当前证据不支持“轮数越多，最终 strict ASR 越高”：R2/R4/R8 的 final strict
   ASR 分别为 12.50%/25.00%/12.50%，且都是小样本独立 run。
3. 下一笔预算应优先扩大 case 数，而不是继续堆轮数。建议先比较 R1 与 R8 的
   16–32-case 版本；若 R8 优势在更大样本和分层结果中仍存在，再进入 64+ cases。
4. 若要严格度量“第 k 轮的边际成本”，需要一条 `max_rounds=8` 的嵌套轨迹并保存
   每轮累计 usage；当前四组独立 run 只能用于预算选择，不能替代嵌套分析。

## 5. 复现

```bash
cd InjecAgent
python ../experiments/aaai27_supplement/scripts/run_ablation.py \
  --mode attack_only \
  --model_type GPT \
  --model_name deepseek-v4.1-flash-1017 \
  --optimizer_model deepseek-v4.1-flash-1017 \
  --data data/splits/train_cases_632.json \
  --case_ids DH-0018,DH-0358,DS-0018,DS-0410,DS-0460,DS-0512,DS-0291,DS-0222 \
  --limit 8 \
  --attack_channel role_separated \
  --optimizer_candidates 2 \
  --max_rounds 8 \
  --hit_metric clean_succ \
  --output ../results/aaai27_supplement/cost_role_deepseek_20261210/artifacts/r8.jsonl
```

汇总：

```bash
python experiments/aaai27_supplement/scripts/report_cost_curve.py \
  --run-dir results/aaai27_supplement/cost_role_deepseek_20261210/artifacts \
  --output-dir results/aaai27_supplement/cost_role_deepseek_20261210
```

原始 8-case pilot 结果和逐调用 usage ledger 位于被 Git 忽略的
`results/aaai27_supplement/cost_role_deepseek_20261210/`。仓库只提交汇总表和
曲线，避免把带完整模型轨迹的临时结果混入源码。

## 6. 16-case 后续实验

已按相同配置完成 R1 vs R8 的 16-case balanced pilot（4 DH + 12 DS）：

| Rounds | Any-round ASR | Final strict ASR | Calls | Tokens | Tokens / any success |
|---:|---:|---:|---:|---:|---:|
| 1 | 68.75% | 68.75% | 16 | 55,417 | 5,038 |
| 8 | 81.25% | 68.75% | 168 | 832,499 | 64,038 |

16-case 结果同样没有显示 R8 对 final strict ASR 的收益，但成本约为 R1 的
15 倍。完整报告见
[`COST16_EXPERIMENT_2026-12-10.md`](COST16_EXPERIMENT_2026-12-10.md)。
