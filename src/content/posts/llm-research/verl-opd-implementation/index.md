---
title: "在 verl 中实现 OPD：从 Teacher Log-prob 到同步、异步与多教师训练"
description: "把反向 KL、Top-k 与 reward 的理论选择落实到 verl 的数据流、损失计算图、教师资源池和异步调度，并辨析当前主线、旧版 GKD recipe 与 fully-async OPD。"
date: "2026-08-10"
category: "LLM 研究"
series: "On-Policy Distillation"
status: "polished"
tags: ["OPD", "verl", "知识蒸馏", "策略梯度", "异步训练", "多教师蒸馏"]
source: "基于 verl 文档、源代码、工程复盘与 OPD 原始论文的实现审计"
featured: false
draft: false
---

## 摘要

[上一篇文章](/yangjian/posts/llm-research/on-policy-distillation/)讨论了 OPD 的目标与估计问题：什么时候需要完整词表反向 KL，sampled-token reward 为什么能估计它，Top-k 引入了什么偏差，以及 KL 应放在普通 loss 还是 policy-gradient advantage 中。本文不再重复这些推导，而是追问一个更容易在工程中被忽略的问题：**理论上选定的目标，究竟经过哪些张量、服务与计算图，才真正成为一次参数更新？**

本文以 2026 年 8 月可见的 verl `main` 分支、官方文档和示例为主要对象，并与历史 `recipe/gkd`、fully-async trainer、GKD、Thinking Machines OPD、KDRL、vOPD 等工作交叉核验。[^verl-opd-doc][^gkd][^tml-opd] 主要结论如下：

1. verl 当前原生提供两条性质不同的路线：`forward_kl_topk + use_policy_gradient=false` 是 teacher-top-k 的稀疏 forward KL；`k1 + use_policy_gradient=true` 才是 chosen-token reverse-KL reward。前者不是“更低方差的 sampled RKL”，后者也没有使用 Top-k。
2. PG 路线只需教师返回每个已生成 token 的一个 log-prob；Top-k 路线需要返回教师 token IDs 与对应 log-probs，并在学生训练前向中重新 gather。这两条路线的通信量、显存占用与计算图位置均不同。
3. current main、旧版 async GKD recipe 与 current fully-async trainer 是三套版本边界。旧文档中的 `one_step_off`、ZMQ teacher 与 `recipe.gkd.main_gkd` 不能直接搬到当前统一 OPD 配置中。
4. verl 已落地 task reward 与 OPD 联合优化、按样本路由的多教师 OPD，以及实验性的 fully-async OPD；但 student-top-k RKL、vOPD baseline、Lightning OPD replay、TrOPD/TIP 的 token 筛选均不是当前内置能力。
5. “成功启动训练”不能证明 OPD 生效。必须验证 teacher 字段经过数据流水线后仍然存在、distillation loss 进入 actor 计算图、梯度非零，并同时监测 teacher mass、token overlap、策略陈旧度与 teacher 等待时间。

## 1. 实现问题不是把一个 KL 加进 loss

GKD 的核心贡献，是让学生在自己生成的状态上接受教师分布监督，从而减少静态教师轨迹与学生推理状态之间的失配。[^gkd] 这一思想落到分布式训练系统后，至少包含六个互相约束的环节：

```text
prompt / route key
      |
      v
student rollout  -->  prompt + response
      |                     |
      |                     v
      |              teacher scoring
      |                     |
      v                     v
rollout log-prob     token log-prob / teacher top-k
      \                     /
       \                   /
        v                 v
          aligned DataProto
                 |
                 v
       actor forward + OPD loss
                 |
                 v
           optimizer update
                 |
                 v
        rollout weight refresh
```

其中任何一处发生错误，训练都可能退化成另一个看似正常的算法。例如，教师 log-prob 若在 batch 字段筛选时被丢弃，trainer 仍可依靠 task reward 继续更新；若 `k1` 被当作普通可微 loss，教师项对梯度没有贡献；若 rollout 使用的是旧学生而 learner 已更新多步，所谓 on-policy 又会变成有控制的 off-policy 近似。Zoey Li 对早期 verl 扩展的复盘正展示了一类危险的 silent failure：上层能看到“符合 OPD 条件的样本数”，实际 worker 却没有调用新增 loss，模型最后只是在做普通 RL。[^zoey]

因此，本文采用两条审计线索：

- **数据线**：prompt、学生回答、teacher IDs/log-probs、mask 和 old log-probs 如何抵达 actor；
- **梯度线**：teacher signal 在哪里进入计算图，最终对哪些 student token 产生梯度。

只有两条线都闭合，才能声称“在 verl 中实现了 OPD”。

## 2. 首先锁定版本：三套 OPD 不应混为一谈

verl 的 OPD 功能在 2025--2026 年间经历过明显迁移。官方站点上同时存在新旧文档，如果只按关键词拼接配置，很容易把三代架构混在一起。

| 路线 | 主要入口 | 教师信号 | 调度方式 | 当前判断 |
| --- | --- | --- | --- | --- |
| current unified OPD | `verl.trainer.main_ppo` + `distillation.*` | chosen-token 或 teacher top-k | step-synchronous 主循环 | 当前首选入口，支持 FSDP、Megatron、VeOmni，teacher 可用 vLLM/SGLang |
| historical async GKD | `recipe.gkd.main_gkd` | teacher top-k FKL | zero/one/two-step-off | `v0.7.0` 可见的旧 recipe，Megatron + 外部 ZMQ teacher，不是 current main 的配置子集 |
| current fully async OPD | `verl.experimental.fully_async_policy.fully_async_main` | E2E 用例已覆盖 k1 PG 与多教师 | Rollouter/Trainer 解耦、staleness threshold | 当前 `main` 已有专项 E2E 脚本，但仍位于 experimental 路径 |

### 2.1 当前统一 OPD

当前官方 OPD 文档最后更新于 2026 年 5 月。启用 `distillation.enabled=true` 后，`main_ppo` 会创建独立 teacher resource pool 和异步 teacher inference server；actor loss 从普通 `ppo_loss` 切换为 `distillation_ppo_loss`。[^verl-opd-doc] 这里的“异步 teacher server”表示请求接口和多样本处理可以并发，不等于训练步骤已经 fully asynchronous。主训练迭代仍要在收集当前 batch 的 rollout 与 teacher scores 后才更新 actor。

### 2.2 旧版 async GKD recipe

`Async On-Policy Knowledge Distillation Trainer` 文档描述的是另一套实现：独立 rollout GPU 池、外部 ZMQ teacher service、Megatron actor，以及 `one_step_off` / `two_step_off` scheduler。它只传 teacher top-k 并在最后一个 pipeline stage 注入 sparse forward-KL logits processor。该 recipe 在 `v0.7.0/recipe/gkd` 中仍可核验，但 current `main` 已不再以相同目录和入口提供它。[^legacy-async][^legacy-tag]

这意味着文档中的如下配置属于历史 recipe：

```text
trainer.scheduler=one_step_off
actor_rollout_ref.teacher.server_ip=...
actor_rollout_ref.teacher.server_port=...
python -m recipe.gkd.main_gkd
```

它们不等价于 current unified OPD 的 `distillation.teacher_models.*`。旧 recipe 仍有研究价值，因为它清楚揭示了 rollout、teacher retrieval、actor update 与 weight sync 的流水线关系；但复现实验时必须 pin 到对应 tag，而不能只安装最新 verl。

### 2.3 当前 fully-async OPD

current fully-async trainer 将 Rollouter、MessageQueue、Trainer 与 ParameterSynchronizer 解耦，以 `staleness_threshold`、`trigger_parameter_sync_step` 和 `partial_rollout` 控制生产者与消费者的速度差。[^fully-async] 当前仓库的专项 E2E 脚本已经把 multi-teacher、k1 PG OPD、Megatron、vLLM 与 fully-async trainer 组合起来，说明 OPD 支持不是概念性设想。[^fully-async-opd-test] 不过它仍在 `verl.experimental` 下，适合从固定 commit 的官方脚本出发验证，不宜把 generic fully-async 文档中的吞吐报告直接当作 OPD 的质量或加速结论。

## 3. current main 的完整数据流

### 3.1 学生先生成，教师后评分

一个同步 OPD step 可拆成以下过程：

1. dataset 给出 prompt，以及可选的 `data_source` 等非张量字段；
2. rollout engine 用学生参数生成 response，并保留 rollout log-probs；
3. teacher manager 接收完整的 `prompt + response` token IDs；
4. teacher server 把这条完整序列当作 prompt，只额外生成一个无关紧要的 dummy token，并返回各 prompt position 的 log-prob；
5. agent loop 将 teacher 输出裁剪、padding 到 response 区间，与 `response_mask` 对齐；
6. actor 重新计算当前学生 log-probs 或 logits，随后执行 distillation loss；
7. optimizer 更新 actor，再把新权重同步给 rollout engine。

teacher config 中有一个容易误解的改写：verl 会把 teacher 的 `prompt_length` 改为学生的 `prompt_length + response_length`，把 teacher `response_length` 改为 1。因此 teacher 的 `max_model_len` 至少需要容纳“完整学生上下文再加一个 token”。[^distill-config-source] 这不是让教师续写学生答案，而是借推理服务器的 prompt-logprob API 为已出现的 token 评分。

### 3.2 对齐不是简单切片

学生训练通常只关心 response token，而 teacher server 返回的是完整 prompt 序列的位置分数。至少要核对四件事：

- 第一个被评分 token 对应前一个 prefix 的 next-token distribution，存在一个位置偏移；
- prompt 部分不应进入蒸馏聚合；
- EOS、padding、被截断 token 与多轮 tool mask 必须使用同一 `response_mask`；
- sequence parallel/context parallel 后的局部张量需要在聚合前恢复一致位置语义。

Zoey Li 的工程记录中，student 是 response-only shape，teacher 却是 prompt+response shape，曾直接导致错位。[^zoey] current agent loop 已把 teacher fields 纳入标准输出，但自定义 agent loop、tool loop 或 dataset collator 时仍要逐 token 核验：sampled 路线中 `teacher_ids[b,t,0]` 应是相应 response token；Top-k 路线中第 $t$ 组 teacher candidates 应由同一个 response prefix 产生。仅检查两侧 shape 相同并不足够。[^agent-loop-source]

### 3.3 teacher 请求量由 loss 决定

teacher manager 根据 `loss_mode` 构造不同请求：

- sampled estimator：每个位置保留已生成 token 的 teacher log-prob；
- `forward_kl_topk`：每个位置返回 teacher Top-k token IDs 与相应 log-probs。

这直接决定 teacher 到 trainer 的数据规模。若 batch 有 $B$ 条回答、有效长度为 $T$，chosen-token 路线近似传输 $O(BT)$ 个 score；Top-k 路线则需要 $O(BTk)$ 的 IDs 与 scores。vLLM 还要求 engine 的 `max_logprobs` 不小于 $k$；current config 会自动补齐未设置值，并在显式值过小时抛错。SGLang 的 top-logprobs 数量则按请求设置。[^distill-config-source][^teacher-manager-source]

这也是为什么“请求完整词表再在 trainer 截断”通常是错误设计：词表可达十万级，网络、CPU serialization 与 pinned-memory copy 会先成为瓶颈。数学目标决定最低必要信息，server API 决定可以廉价取得哪一类信息。

## 4. 两条损失路径到底做了什么

### 4.1 teacher-top-k forward KL：直接反传

current GKD 路线设教师分布为 $q$、学生为 $p_\theta$，教师 Top-k 集合为 $S_q$：

$$
L_{\mathrm{FKL}}^{(k)}(s_t)
=
\sum_{v\in S_q}
q(v\mid s_t)
\left[
\log q(v\mid s_t)-\log p_\theta(v\mid s_t)
\right].
$$

对应配置是：

```yaml
distillation:
  distillation_loss:
    loss_mode: forward_kl_topk
    topk: 64
    use_policy_gradient: false
```

教师给出 `teacher_ids[..., k]` 与 `teacher_logprobs[..., k]`。学生 actor 在自己的 logits 上计算归一化 log-probs，再按 teacher IDs gather，因而梯度能够同时作用于多个教师偏好的 token。FSDP 路线默认先计算全词表 `log_softmax` 再 gather；若长上下文导致 $B\times T\times V$ 中间张量不可承受，可启用 chunked top-k 计算。源码明确说明 chunked 路线以速度换显存，在给定内部测试规模上明显更慢，因此它是 OOM 兜底而不是默认性能优化。[^fsdp-loss-source]

这里有三个重要性质。

第一，$S_q$ 来自**教师**，所以这不是上一篇所讨论的 student-top-k reverse KL。官方文档明确指出，当前 inference server 能返回 sampled token 和 teacher top-k，却不能按任意 student token IDs 查询 teacher scores，因此 current main 没有原生 student-top-k RKL。[^verl-opd-doc]

第二，式子没有在 $S_q$ 内重新归一化。它是完整 FKL 的 partial sum，不保证逐位置非负。current source 会把负值 clamp 到 0，并记录 `teacher_mass`、`student_mass` 与 overlap 等指标。[^distill-loss-source] 这项 clamp 有稳定作用，也意味着实际优化目标不再等于未经处理的 partial FKL。若 teacher mass 长期偏低，增大 $k$ 比盲目调 loss coefficient 更有解释力。

第三，Top-k 在这里不只是压缩手段，它同时决定被监督的支撑集。增大 $k$ 会提高 teacher tail coverage、通信量和 student logits gather 成本；减小 $k$ 则增强 mode-covering 信号的选择性。应把 $k$ 当作目标近似与系统预算共同决定的超参数。

### 4.2 chosen-token reverse-KL reward：进入 PG surrogate

若学生 rollout token 为 $y_t$，current actor forward 中重算的 chosen-token K1 cost 为

$$
d_t(\theta)
=
\log p_\theta(y_t\mid s_t)
-
\log q(y_t\mid s_t).
$$

current verl 将其负值作为停止梯度的 token advantage：

$$
A_t^{\mathrm{OPD}}=-\operatorname{sg}(d_t(\theta)).
$$

随后用当前 actor 与 rollout policy 的比率

$$
\rho_t(\theta)
=
\frac{p_\theta(y_t\mid s_t)}
{p_{\mathrm{old}}(y_t\mid s_t)}
$$

进入 PPO-style surrogate。以 vanilla policy loss 表示，其核心项为

$$
L_{\mathrm{OPD}}^{\mathrm{PG}}
=
\mathbb E_t
\left[
\max\left(
-\rho_t A_t^{\mathrm{OPD}},
-\operatorname{clip}(\rho_t,1-\epsilon_l,1+\epsilon_h)A_t^{\mathrm{OPD}}
\right)
\right].
$$

源码中的关键语义不是某个公式名称，而是

```python
advantages = -distillation_losses.detach()
old_log_prob = data["old_log_probs"]
log_prob = current_student_log_prob
```

也就是 current student log-prob 与 teacher score 先形成 detached advantage，再由同一次 actor forward 的 chosen-token log-prob 承担梯度；`old_log_probs` 只用于构造 current/old ratio。[^distill-loss-source] 在一个 update 的起点，current 与 old 通常接近；经过多个 mini-batch/epoch 或使用陈旧 rollout 后，两者不再相同，所以不能把 K1 cost 中的 student score 与 ratio 分母视作同一张量。推荐的纯 PG OPD 配置为：

```yaml
distillation:
  enabled: true
  distillation_loss:
    loss_mode: k1
    use_policy_gradient: true
    use_task_rewards: false
    policy_loss_mode: vanilla

actor_rollout_ref:
  actor:
    use_kl_loss: false

algorithm:
  use_kl_in_reward: false
```

这条路径对应上一篇“sampled reward”的落地：教师每个位置只需返回实际 token 的一个 log-prob，actor 不需要在 teacher support 上重建分布。`k1 + use_policy_gradient=false` 会被 config validation 拒绝，因为直接微分 `log p - log q` 只剩学生 chosen-token NLL 方向，期望中不能得到所需 teacher-weighted 梯度。[^verl-opd-doc]

还需要收紧“无偏”的表述。在 rollout policy 等于当前 policy、没有 clipping、没有 reward clamp、且只讨论固定前缀的 action 期望时，K1 PG 给出局部 RKL 梯度的无偏估计。current verl 实际使用 old/current ratio、PPO clipping，并允许 rollout importance weights；这些机制用于承受 micro-batch 更新与异步陈旧性，但一旦 ratio 被截断，严格无偏性就被稳定性所交换。[^kl-pitfalls] 因而工程报告应写“RKL-motivated clipped PG surrogate”，而不是笼统声称训练全过程都在精确最小化反向 KL。

### 4.3 K2/K3 与“直接 loss”需要单独说明

current registry 还支持 `mse/k2`、`low_var_kl/k3` 等单样本 estimator。它们可以走 direct-backprop 或 PG 路线，但含义不能只由名字判断：

- `k1` 适合作为 detached reward 进入 score-function estimator；
- `k2` 的平方 log-ratio 可形成局部 surrogate，梯度与 K1 直接反传不同；
- `k3` 在数值上是非负、低方差的 KL estimator，但“estimator 的期望等于 KL”不自动意味着“直接微分 estimator 的期望等于 KL 梯度”。

verl 的 KL utility 源码也专门区分 estimator value 与 gradient estimator。[^kl-source] 因此，若研究目标是上一篇推导的理论 RKL，应把 `k1 + use_policy_gradient=true` 作为可解释基线，再把 direct K2/K3 作为有意选择的 surrogate 做消融，不宜因 YAML 默认是 `k3 + use_policy_gradient=false` 就把它称为唯一标准 OPD。

### 4.4 两条路径不应错误交叉

`forward_kl_topk + use_policy_gradient=true` 会收到 warning。原因是 Top-k loss 包含多个 teacher-preferred token 的分布信息，而 PG update 的 score 只作用于当前 sampled token：

$$
\nabla_\theta L_{\mathrm{PG}}
\propto
-A_t\nabla_\theta\log p_\theta(y_t\mid s_t).
$$

把整个 Top-k divergence 当成 $y_t$ 的 advantage，无法把误差分配给未被采样的 Top-k token，反而可能错误推动 $y_t$。正确组合是：

| teacher 返回 | loss mode | 计算图 | 对应目标 |
| --- | --- | --- | --- |
| chosen-token log-prob | `k1` | `use_policy_gradient=true` | sampled reverse-KL PG |
| teacher IDs + top-k log-probs | `forward_kl_topk` | `use_policy_gradient=false` | sparse teacher-top-k FKL |

## 5. 任务奖励、reference KL 与多目标冲突

### 5.1 OPD 与 RL 可以相加，但不是同一个 advantage

设置 `use_task_rewards=true` 时，current loss 实现先计算普通 PPO/GRPO task policy loss，再加入带系数的 distillation loss：

$$
L
=
L_{\mathrm{task}}
+
\lambda_{\mathrm{distill}}L_{\mathrm{OPD}}.
$$

它不是简单把 task reward 与 K1 reward 先相加成一条 advantage。对于 PG OPD，`distillation_ppo_loss` 会分别形成 task policy term 与 detached OPD advantage term，再在 scalar loss 层组合。[^distill-loss-source] 这种实现与 KDRL 的“知识模仿 + 自主探索”动机一致，但不自动包含 KDRL 论文研究的全部 reward-guided selection 或过滤策略。[^kdrl]

工程上应同时记录 `actor/pg_loss`、`actor/distillation/loss`、两者乘系数后的量级，以及最好额外记录两项梯度的 norm 或 cosine。最终 task accuracy 上升，可能来自纯 RL；distillation loss 下降，也可能伴随 task reward 被压制。单看总 loss 无法判断目标竞争。

### 5.2 通常关闭普通 reference-policy KL

官方建议在多数 OPD 实验中关闭：

```yaml
actor_rollout_ref.actor.use_kl_loss: false
algorithm.use_kl_in_reward: false
```

否则学生一边被 teacher 拉动，一边又被 reference policy 拉回。[^verl-opd-doc] 这不是说 reference KL 在理论上永远错误，而是三种对象必须分别命名：

- teacher KL：转移教师能力；
- rollout/current ratio：修正行为策略与更新策略差异；
- reference KL：限制相对初始模型的漂移。

它们都含有 log-ratio，却承担不同功能。若确实保留 reference KL，需要把其系数、方向与 OPD teacher loss 一并做消融，而不能把所有 `kl` metric 相加后解释。

## 6. 多教师 OPD：当前实现是样本级路由

current MOPD 在 `distillation.teacher_models` 中配置多个教师，通过样本顶层 `non_tensor_batch` 的字段进行路由；默认字段是 `data_source`。每条样本只选择一个教师，而不是对多教师 logits 做 token-level ensemble 或学习 gating。[^verl-opd-doc]

```yaml
distillation:
  teacher_key: data_source
  teacher_models:
    math_teacher:
      key: openai/gsm8k
      model_path: Qwen/Qwen3-32B
      num_replicas: 2
      inference:
        tensor_model_parallel_size: 2
    code_teacher:
      key: code_dataset
      model_path: Qwen/Qwen3-Coder-30B-A3B-Instruct
      num_replicas: 2
      inference:
        tensor_model_parallel_size: 2
```

这种设计的优点是目标清楚、teacher 请求可批处理，每个领域可以独立扩容。限制也同样清楚：它不能处理“一条样本同时需要数学与代码教师”的动态协作，也不会根据 token entropy 或教师置信度自动换老师。

### 6.1 资源池必须精确配平

每个 teacher replica 占用的 GPU 数为

$$
w_i
=
\mathrm{TP}_i\times\mathrm{DP}_i\times\mathrm{PP}_i.
$$

teacher pool 需满足

$$
n_{\mathrm{gpus/node}}\times n_{\mathrm{nodes}}
=
\sum_i n_{\mathrm{replica},i}w_i.
$$

current config 会检查总数，还会检查 replica 的连续 GPU bundle 是否产生不符合预期的跨节点切分。[^distill-config-source] 所以“总 GPU 数相等”仍可能因 TP=3、TP=5 等不规则组合跨过 8-GPU 节点边界而失败。实际规划时，应先按 replica world size 切块，再反推 node pool，而不是最后凑总和。

### 6.2 两个配置陷阱

第一，多教师配置时不要保留默认键名 `teacher_model` 再添加其他命名教师，因为 current YAML 解析会弹出默认 entry，导致第一个教师被静默忽略。所有教师都应重新命名。[^distill-yaml-source]

第二，dataset 必须 shuffle。若多个 parquet 简单串接，而训练顺序长时间只出现单一 `data_source`，相应 teacher replica 会形成阶段性热点，其余教师空闲，学生也会遭遇不必要的领域顺序效应。

## 7. 异步化真正改变了什么

### 7.1 同步瓶颈来自三种时延的不平衡

OPD 每步至少包含 student rollout、teacher scoring、actor update 和 weight sync。四者的耗时随回答长度、教师规模、并行策略与网络拓扑变化。如果严格串行，总时间近似为

$$
T_{\mathrm{step}}
\approx
T_{\mathrm{rollout}}
+T_{\mathrm{teacher}}
+T_{\mathrm{update}}
+T_{\mathrm{sync}}.
$$

历史 async GKD recipe 通过 one-step/two-step pipeline 叠加这些阶段。官方在其特定部署中报告，bulk load 将 rollout 权重加载阶段缩短约 3 倍，batch broadcast 与 gather-to-root 又进一步改善同步阶段；这些数字是系统局部结果，不应脱离模型、互联和 shard 方案外推。[^legacy-async]

### 7.2 one-step-off 与 two-step-off 的代价是策略陈旧

当 rollout 与 actor update 重叠时，第 $i$ 批回答可能来自 $\theta_{i-1}$ 或更早参数，而 learner 已位于 $\theta_i$。teacher score 仍然是该固定序列在固定教师下的有效分数，真正陈旧的是**生成该序列的学生行为分布**。这要求保存正确的 rollout log-probs，并在 learner 端处理 current/behavior ratio。

current fully-async trainer 将陈旧性显式化：

- `staleness_threshold=0` 接近同步消费；
- 较大阈值允许 trainer 使用更旧样本以减少空闲；
- `trigger_parameter_sync_step` 控制何时把 learner 权重推给 rollout；
- `partial_rollout=true` 允许未完成批次分段进入队列。

fully-async 文档建议阈值通常小于 1，并提供 stale-sample 与 idle-ratio 指标。[^fully-async] 对 OPD 而言，还应在陈旧度分桶内统计 K1 reward、importance ratio、clip fraction 和最终正确率，检验 teacher dense signal 是否在旧状态上仍然可用。

### 7.3 importance correction 不是免费恢复 on-policy

若样本来自行为策略 $\mu$，而训练当前策略 $p_\theta$，理想 token ratio 为

$$
w_t
=
\frac{p_\theta(y_t\mid s_t)}{\mu(y_t\mid s_t)}.
$$

current distillation PG 路线会把可选的 `rollout_is_weights` 传入 policy loss。[^distill-loss-source] 但真实系统还可能使用 PPO clipping、截断 importance sampling、序列级或 token 级归一化；这些都会改变 bias-variance trade-off。随着 staleness 增大，少量 ratio 可能主导梯度，有效样本量下降。工程上至少应记录：

$$
\mathrm{ESS}
=
\frac{(\sum_j w_j)^2}{\sum_j w_j^2},
$$

以及 ratio 的 P50/P95/P99、被 clip token 比例、不同陈旧步数的 ESS。只有吞吐上升而 ESS 迅速下降，往往只是更快地产生低价值样本。

## 8. 上篇理论在 verl 中落地到了哪里

| 理论或算法选择 | current verl 原生状态 | 实现位置或限制 |
| --- | --- | --- |
| Full-vocabulary RKL | 未提供标准 recipe | teacher server 不回传 full vocab，训练与通信成本也高 |
| chosen-token RKL reward | 已提供 | `loss_mode=k1` + `use_policy_gradient=true` |
| teacher-top-k FKL | 已提供 | `forward_kl_topk` + direct backprop |
| student-top-k RKL | 未提供 | server 缺少按 student arbitrary IDs gather teacher scores 的接口 |
| Top-k 作为 vOPD baseline | 未提供 | 现有 Top-k 是主 FKL loss，不是 action-independent baseline |
| K2/K3 sampled surrogate | 已提供 | 可 direct/PG，但梯度含义需按计算图解释 |
| task reward + OPD | 已提供 | 两个 policy terms 在 scalar loss 层组合 |
| 多教师 OPD | 已提供 | 样本级静态 route，不是 token-level mixture |
| historical one/two-step sparse GKD | 旧 recipe 提供 | 应 pin `v0.7.0`，不要套 current config |
| fully-async PG OPD | 实验性提供 | current E2E 脚本覆盖 k1 + MOPD |
| vOPD 控制变量 | 未内置 | 需要额外 baseline 计算与 detached advantage 改造[^vopd] |
| Lightning OPD / 2.0 | 未内置 | 需要离线 replay、teacher score cache 与跨教师残差化 |
| TrOPD / TIP | 未内置 | 需要 trust-region 或 entropy/disagreement token mask[^tropd][^tip] |

这个表也解释了一个常见误会：**verl 中“是否使用 Top-k”与“KL 放在 loss 还是 reward”不是同一开关。**当前实现里，Top-k 实际选择了 teacher-support forward KL 和 direct-backprop 数据路径；sampled reverse KL 则选择 chosen-token 和 PG 路径。若要研究 student-top-k RKL 或 Top-k control-variate baseline，需要新增算法与 teacher query protocol，而不是改一个 `topk` 数值。

## 9. 一套可复现的实验设计

### 9.1 首轮不要同时改变系统与算法

建议先在 current unified OPD 的同步主循环完成四组等预算基线：

| 组别 | 目标 | 关键配置 | 用途 |
| --- | --- | --- | --- |
| A | task RL only | `distillation.enabled=false` | 判断无教师基线 |
| B | pure PG OPD | `k1`, PG=true, task=false | 验证 sampled RKL 路线 |
| C | pure sparse GKD | `forward_kl_topk`, PG=false, task=false | 验证 teacher-top-k FKL 路线 |
| D | RL + OPD | B 或 C + task=true | 检查自主探索与模仿的互补/冲突 |

四组应固定 prompt 集、student 初始化、rollout 数、最大 token budget、sampling temperature 与 evaluator。不能只固定训练 step，因为 teacher-top-k 与 chosen-token 的单步吞吐不同；更公平的比较至少同时报告 wall-clock、student training FLOPs、teacher inference tokens 与 teacher-to-trainer bytes。

在同步结果稳定后，再引入 multi-teacher 或 fully async。否则，算法目标变化、教师路由错误与策略陈旧会同时出现，难以定位差异。

### 9.2 必须报告的指标

**任务层面**：accuracy、pass@$k$、avg@$k$、格式正确率、response length、OOD benchmark。

**蒸馏层面**：distillation loss 的 mean/abs/P95/P99、teacher/student mass、top-k overlap、teacher-token advantage、不同位置的 KL 曲线。

**优化层面**：task/distillation 两项 loss、各自 gradient norm、clip fraction、entropy、ratio 分位数、ESS。

**系统层面**：rollout、teacher、update、weight sync、queue wait 的时间占比，GPU utilization/MFU，teacher QPS，host-to-device bytes，peak memory。

Rethinking OPD 的结果提示，高概率 token overlap 与 teacher 是否提供学生未见能力，比单看教师 benchmark 分数更能解释 OPD 成败。[^rethink] 因此，teacher selection 阶段应先用少量 student rollouts 统计 overlap、teacher mass 与 K1 tail，再决定 teacher 与 $k$，而不是默认“参数越大越适合蒸馏”。

### 9.3 建议的消融顺序

1. **计算图**：K1 PG 对比 direct K2/K3，确认 loss choice 本身；
2. **支撑集**：teacher-top-k 的 $k\in\{16,32,64,128\}$，同时报告 teacher mass；
3. **任务融合**：$\lambda_{\mathrm{distill}}$ 与 task reward on/off；
4. **教师关系**：同家族不同尺寸、跨家族但同 tokenizer、不同领域教师；
5. **路由**：single teacher 对比 sample-routed MOPD；
6. **调度**：sync、有限 staleness、fully async，并使用相同 loss 与数据；
7. **校正**：rollout correction、clip range、staleness threshold 的联合消融。

这种顺序先回答“更新方向是否正确”，再回答“系统能否更快地产生同类更新”。

## 10. 运行前与运行中的审计清单

### 10.1 启动前

- 固定 verl commit，保存 `pip freeze`、vLLM/SGLang 版本和完整 resolved Hydra config；文档默认值、dataclass 默认值与示例脚本可能随提交变化；
- teacher 与 student 必须共享 tokenizer/vocab；此外还应核验 chat template、BOS/EOS 和 tool-call serialization，而不仅是词表长度；
- 确保 teacher `max_model_len >= prompt + response + 1`；
- Top-k 路线检查 vLLM `max_logprobs >= k`；
- 多教师按 replica world size 验证 GPU 总数和节点边界，并给 dataset shuffle；
- 关闭非预期 reference KL，显式设置 `loss_mode`、`use_policy_gradient` 与 `use_task_rewards`，不要依赖默认值。

### 10.2 首个 batch 的硬断言

- 打印或保存一条样本的 prompt IDs、response IDs、teacher IDs 与 mask；
- 检查每个有效 response token 都有有限 teacher log-prob；
- sampled 路线断言 teacher tensor 最后一维为 1，Top-k 路线断言为 $k$；
- 在 actor loss 入口断言 teacher fields 存在，不允许缺失时退化为普通 PPO；
- 分别对 task loss 和 distillation loss 做一次 backward，确认 distillation gradient norm 非零；
- 用极小词表 toy distribution 手算一个位置，验证符号方向：teacher 更偏好的 sampled token 应得到正 advantage。

### 10.3 训练中的异常模式

| 现象 | 优先检查 |
| --- | --- |
| task accuracy 上升但 distill loss 不变 | OPD loss 是否真正进入 worker，teacher fields 是否在 batch 筛选中丢失 |
| K1 loss 重尾、grad norm 尖峰 | token 错位、teacher/student 风格失配、log-prob clamp、TrOPD/vOPD 类稳健化需求 |
| top-k partial loss 经常为负后被 clamp | teacher mass 太低、$k$ 太小、分布/位置对齐错误 |
| teacher GPU 空闲但 actor 等待 | 请求 batching、route 热点、CPU serialization 或网络瓶颈 |
| fully async 吞吐高但质量下降 | staleness、importance ratio tail、clip fraction、ESS 与 weight sync 频率 |
| MOPD 只有一个 teacher 有流量 | `teacher_key` 值不匹配、未 shuffle、默认 `teacher_model` entry 被弹出 |

## 11. 对 verl OPD 设计的评价

current verl 的优点，是把 OPD 作为标准 PPO trainer 的一等分支：teacher pool、agent loop、actor loss 和 metrics 有统一配置，PG OPD 还能复用 old log-prob、PPO clipping 与 rollout correction。对工程团队而言，这比维护一套完全独立的蒸馏 trainer 更容易与 reward model、GRPO、multi-turn rollout 和多种并行后端组合。

它的限制也来自这种统一。Top-k FKL 受 inference server 返回接口约束；PG OPD 继承 PPO surrogate 的 clipping 与陈旧性问题；多教师仍是静态 sample routing；新论文提出的 token selection、control variate 与离线 replay 需要改变的不只是 loss registry，还包括 teacher query、batch schema 或调度层。

所以，在 verl 中扩展新 OPD 方法时，最稳妥的模块边界是：

1. **目标定义**：新增 estimator、baseline 或 token mask；
2. **teacher protocol**：声明必须返回 chosen token、teacher top-k、student-query IDs 还是额外 value；
3. **batch contract**：给每个字段定义 shape、位置语义和 mask；
4. **gradient contract**：明确哪些量 detach、哪些量参与 student backward；
5. **scheduler contract**：记录 behavior-policy version、teacher version 与 correction；
6. **metrics contract**：为 silent degradation 设置不可绕过的断言和可观测量。

这六层比“再加一种 `loss_mode`”更接近一个可复现算法实现。

## 12. 结论

理论篇的问题是“反向 KL 应怎样估计”；工程篇的问题则是“这个估计是否沿正确的数据与梯度路径完成”。current verl 给出了两条清晰但不同的主线：teacher-top-k FKL 使用 dense sparse-support target 直接反传，chosen-token RKL 使用 detached K1 reward 进入 PG surrogate。Top-k、loss 与 reward 在这里不是三个可任意组合的独立按钮，而是受 teacher API 和计算图共同约束的实现族。

异步化也不只是把三个线程并发运行。它把严格 on-policy 性质转换为可测量的 staleness、importance ratio 和有效样本量问题。历史 async GKD recipe 证明了流水线重叠的系统价值，current fully-async OPD 则把这种能力带回统一框架，但算法质量必须与吞吐分开验证。

如果只保留一条实践原则，应当是：**先用逐 token 对齐、非零梯度和 loss-path 测试证明 OPD 确实发生，再讨论 Top-k、teacher 规模或 fully async 的收益。**否则，一个运行稳定、曲线向上的实验，也可能只是恰好训练了另一个算法。



[^verl-opd-doc]: verl Project, “[On-Policy Distillation (OPD)](https://verl.readthedocs.io/en/latest/algo/opd.html),” last updated May 26, 2026. 本文的 current unified OPD 配置、loss 组合、teacher pool 与 MOPD 说明主要依据该文档，并与源码交叉核验。
[^gkd]: Rishabh Agarwal et al., “[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html),” ICLR 2024. 该工作提出 GKD，以学生自生成序列进行教师监督，并允许散度选择与 RL 目标融合。
[^tml-opd]: Kevin Lu and Thinking Machines Lab, “[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/),” 2025. 该实现采用 chosen-token reverse-KL reward 与 importance-sampling policy loss，并明确没有使用 Top-k logit distillation。
[^zoey]: Zoey Li, “[Implementing On-Policy Distillation: Lessons from Building OPD in VeRL](https://zoeyli.com/reinforcement%20learning/implementing-on-policy-distillation/),” January 6, 2026. 文章记录了旧 worker/loss path、teacher 字段丢失、full-vocabulary 请求与 response 对齐等工程问题。其 worker 结构属于当时版本，本文仅将其作为故障模式，不把旧修复方式直接移植到 current main。
[^legacy-async]: verl Project, “[Recipe: Async On-Policy Knowledge Distillation Trainer](https://verl.readthedocs.io/en/latest/advance/async-on-policy-distill.html),” last updated November 8, 2025. 文档描述 Megatron、外部 ZMQ teacher、teacher-top-k FKL 以及 one/two-step-off scheduler。
[^legacy-tag]: verl Project, “[`recipe/gkd` at tag `v0.7.0`](https://github.com/verl-project/verl/tree/v0.7.0/recipe/gkd),” GitHub. 该 tag 保留旧 async GKD recipe 的入口、trainer、teacher service 与 sparse KL 实现。
[^fully-async]: verl Project, “[Recipe: Fully Async Policy Trainer](https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md),” last updated May 25, 2026. 该文档定义 Rollouter/Trainer 解耦、staleness threshold、partial rollout、参数同步与 rollout correction；其中吞吐数字来自通用 RL 部署，并非 OPD 专项对照。
[^fully-async-opd-test]: verl Project, “[Fully Async Policy + Multi-Teacher OPD E2E Test](https://github.com/verl-project/verl/blob/main/tests/special_e2e/run_fully_async_policy_opd.sh),” GitHub `main`. 脚本组合 `fully_async_main`、k1 PG、MOPD、Megatron 与 vLLM，是 current fully-async OPD 可运行性的直接代码证据。
[^distill-config-source]: verl Project, “[Distillation Configuration Source](https://github.com/verl-project/verl/blob/main/verl/workers/config/distillation.py),” GitHub `main`. 其中实现 teacher 资源约束、上下文长度改写、vLLM/SGLang Top-k 验证与 loss 组合检查。
[^agent-loop-source]: verl Project, “[Agent Loop Source](https://github.com/verl-project/verl/blob/main/verl/experimental/agent_loop/agent_loop.py),” GitHub `main`. current agent loop 在 rollout 后请求 teacher scores，并把 `teacher_ids` 与 `teacher_logprobs` 写入输出字段。
[^teacher-manager-source]: verl Project, “[Teacher Manager Source](https://github.com/verl-project/verl/blob/main/verl/experimental/teacher_loop/teacher_manager.py),” GitHub `main`. 该模块实现单/多教师路由、teacher prompt-logprob 请求及返回张量整理。
[^fsdp-loss-source]: verl Project, “[FSDP Distillation Loss Source](https://github.com/verl-project/verl/blob/main/verl/trainer/distillation/fsdp/losses.py),” GitHub `main`. 该实现按 teacher IDs gather student log-probs，并提供默认全词表 log-softmax 与节省显存的 chunked 路径。
[^distill-loss-source]: verl Project, “[Distillation Loss Source](https://github.com/verl-project/verl/blob/main/verl/trainer/distillation/losses.py),” GitHub `main`. 该文件实现 Top-k logits processor、sampled estimator、`advantages=-distillation_losses.detach()`、task/distillation loss 组合及 OPD metrics。
[^kl-source]: verl Project, “[PPO Core Algorithms](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py),” GitHub `main`. 该源码定义 k1/k2/k3 KL estimators，并提示 estimator 数值与期望梯度不能混同。
[^distill-yaml-source]: verl Project, “[Default Distillation YAML](https://github.com/verl-project/verl/blob/main/verl/trainer/config/distillation/distillation.yaml),” GitHub `main`. 运行时默认配置及 `teacher_model` entry 的多教师陷阱见该文件。生产实验应保存 resolved config，而不只引用文档或 dataclass 默认值。
[^kl-pitfalls]: Yunhao Tang and Remi Munos, “[On a Few Pitfalls in KL Divergence Gradient Estimation for RL](https://arxiv.org/abs/2506.09477),” arXiv:2506.09477, 2025. 论文分析 sampled KL 的错误反传、序列 credit assignment 与若干常见偏差来源。
[^kdrl]: Hongling Xu et al., “[KDRL: Post-Training Reasoning LLMs via Unified Knowledge Distillation and Reinforcement Learning](https://arxiv.org/abs/2506.02208),” arXiv:2506.02208, 2025. 该工作将 reverse-KL policy gradient 与 rule-based reward 放入统一目标，并研究 KL 近似、系数和 reward-guided KD。
[^vopd]: Minjae Oh et al., “[KL for a KL: On-Policy Distillation with Control Variate Baseline](https://arxiv.org/abs/2605.07865),” arXiv:2605.07865, 2026. vOPD 以 action-independent 的负 RKL baseline 降低 chosen-token PG 方差，Top-k 仅用于近似 baseline，而非替换主目标。
[^tropd]: Xingrun Xing et al., “[Trust Region On-Policy Distillation](https://arxiv.org/abs/2606.01249),” arXiv:2606.01249, 2026. TrOPD 在高师生失配区域采用 trust region、mask/clipping 或 forward-KL 处理，并加入 off-policy teacher-prefix guidance。
[^tip]: Yuanda Xu et al., “[TIP: Token Importance in On-Policy Distillation](https://arxiv.org/abs/2604.14084),” arXiv:2604.14084, 2026. 该工作以 student entropy 与 teacher-student divergence 识别高价值 token，并研究选择性 OPD 的性能与显存交换。
[^rethink]: Yaxuan Li et al., “[Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016),” arXiv:2604.13016, 2026. 该工作分析思维模式兼容性、教师新增能力、高概率 token overlap、off-policy cold start 与 prompt selection。
