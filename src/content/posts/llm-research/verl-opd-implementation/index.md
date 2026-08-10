---
title: "在 verl 中实现 OPD：从 Teacher Log-prob 到同步、异步与多教师训练"
description: "沿着目标选择、teacher 查询、batch 对齐、梯度闭合与系统扩展的链条，梳理 OPD 在 verl 中如何真正成为一次可验证的参数更新。"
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

[上一篇文章](/yangjian/posts/llm-research/on-policy-distillation/)讨论的是 OPD 的理论侧：为什么 on-policy，比静态 SFT 更接近学生真实推理状态；为什么 reverse KL、sampled-token reward、Top-k 近似和 KL 的梯度位置会改变算法含义。本文的任务不是再推一遍 KL，而是回答一个工程问题：**当我们说“在 verl 中实现 OPD”时，理论目标究竟经过哪些 teacher 请求、batch 字段、loss 计算图和调度机制，才真正变成一次学生模型参数更新？**

本文以 2026 年 8 月可见的 verl `main` 分支、官方 OPD 文档和源码为主线，并与 historical async GKD recipe、fully-async trainer、GKD、Thinking Machines OPD、KDRL、vOPD、TrOPD、TIP 等工作交叉核验。[^verl-opd-doc][^gkd][^tml-opd] 结论可以压缩成五句话：

1. OPD 的实现首先不是选框架，而是选**目标与梯度路径**。current verl 原生落地了两条不同路线：teacher-top-k forward KL 的 direct backprop，以及 chosen-token reverse-KL reward 的 policy-gradient surrogate。
2. 目标一旦确定，teacher 查询协议就被锁定。PG reverse-KL 每个 token 只需要教师给出 sampled token 的 log-prob；teacher-top-k FKL 则必须返回 Top-k token IDs 与 log-probs。
3. 数据闭环比公式更容易出错。teacher 给的是完整 `prompt + response` 的 prompt-logprob，actor loss 只应在 response mask 上聚合，位置偏移、padding、EOS、tool mask 都必须逐 token 核验。
4. 多教师和异步不是新 loss，而是同一条链条的系统扩展。多教师改变 teacher routing；异步改变 rollout policy 与 learner policy 的时间关系，必须显式监测 staleness、importance ratio 与有效样本量。
5. 训练能跑起来并不证明 OPD 生效。最小验收标准是 teacher 字段抵达 actor、distillation loss 进入计算图、distillation gradient 非零，并且指标能解释 teacher mass、token overlap、ratio tail 与等待时间。

这篇文章的组织也按这个顺序展开：先把理论目标翻译成实现契约，再讲 current verl 的同步主链路，随后把 task reward、多教师和异步调度放回同一个框架中。

## 1. 从理论问题到实现链条

GKD 的关键转向，是让学生在自己生成的状态上接受教师监督。[^gkd] 这句话听起来像一个训练数据问题，落到 verl 这类分布式 RL 系统中，实际包含一条更长的因果链：

```text
目标选择
  |
  v
teacher 需要返回什么
  |
  v
student rollout 与 teacher scoring 如何对齐
  |
  v
teacher signal 在 actor loss 中如何产生梯度
  |
  v
task reward / 多教师 / 异步调度如何不破坏前面的语义
  |
  v
用哪些指标证明 OPD 确实发生
```

这条链条比“在 PPO loss 旁边加一个 KL”更重要。因为任何一个环节断掉，训练都可能稳定运行，却已经变成另一个算法。Zoey Li 对早期 verl 扩展的复盘就记录过类似 silent failure：上层能统计到符合 OPD 条件的样本，底层 worker 却没有真正调用新增 loss，最后模型实际上只是在做普通 RL。[^zoey]

为了避免这种问题，本文采用两个贯穿全文的检查口径：

- **数据契约**：prompt、学生 response、teacher IDs/log-probs、old log-probs、mask 和 route key 是否以正确 shape 与位置语义抵达 actor；
- **梯度契约**：teacher signal 到底是在 direct differentiable loss 中反传，还是被 detach 成 advantage 后通过 score-function 梯度更新 chosen token。

只有数据契约和梯度契约同时闭合，才能说 OPD 在实现层面成立。

## 2. 第一步：先选择要实现哪一种 OPD 目标

OPD 的实现分歧不是从同步或异步开始，而是从目标函数开始。current verl 中最容易混淆的是两条路线：

| 路线 | teacher 返回 | student 端计算 | 梯度路径 | 更接近的理论对象 |
| --- | --- | --- | --- | --- |
| chosen-token reverse-KL reward | 每个已生成 token 的 teacher log-prob | 当前学生对同一 token 的 log-prob | detached reward + PG surrogate | sampled RKL / Thinking Machines OPD |
| teacher-top-k forward KL | teacher Top-k token IDs 与 log-probs | 学生在 teacher IDs 上 gather log-probs | direct backprop | sparse-support GKD / teacher-top-k FKL |

这张表是全文的入口。后面所有工程细节，包括 teacher server 该返回多少 logprobs、batch 中要保存哪些字段、loss 是否能直接反传、Top-k 是否有意义，都由这里决定。

### 2.1 chosen-token reverse-KL reward

设学生 rollout 在状态 $s_t$ 采样出 token $y_t$，教师分布为 $q$，当前学生分布为 $p_\theta$。current verl 的 K1 distillation cost 可写作：

$$
d_t(\theta)
=
\log p_\theta(y_t\mid s_t)
-
\log q(y_t\mid s_t).
$$

它被转成停止梯度的 OPD advantage：

$$
A_t^{\mathrm{OPD}}
=
-\operatorname{sg}(d_t(\theta)).
$$

然后通过当前策略与 rollout 行为策略的比率进入 PPO-style surrogate：

$$
\rho_t(\theta)
=
\frac{p_\theta(y_t\mid s_t)}
{p_{\mathrm{old}}(y_t\mid s_t)}.
$$

以 vanilla policy loss 表示，核心项为：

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

源码语义可以概括为：

```python
advantages = -distillation_losses.detach()
old_log_prob = data["old_log_probs"]
log_prob = current_student_log_prob
```

这解释了两个常见误解。第一，teacher log-prob 本身不需要可微，它只决定某个 sampled token 的 advantage；真正承担 student 梯度的是同一次 actor forward 中的 `current_student_log_prob`。第二，`old_log_probs` 不是 teacher 分数，它用于 current/old ratio，尤其在多 epoch、micro-batch 或异步消费时修正 rollout policy 与 learner policy 的差异。[^distill-loss-source]

推荐的纯 PG OPD 基线应显式写成：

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

需要注意，“无偏”只能在限定条件下使用：rollout policy 等于当前 policy、没有 clipping、没有 reward clamp，并且只讨论固定前缀的 action 期望时，K1 PG 给出局部 reverse-KL 梯度的无偏估计。current verl 实际采用 old/current ratio、PPO clipping，并允许 rollout correction；一旦 ratio 被截断，严格无偏性就被稳定性所交换。更准确的表述是：这是一个 RKL-motivated clipped PG surrogate。[^kl-pitfalls]

### 2.2 teacher-top-k forward KL

teacher-top-k 路线设教师 Top-k 集合为 $S_q$：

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

这里 teacher 返回 `teacher_ids[..., k]` 与 `teacher_logprobs[..., k]`，student actor 在自己的 logits 上计算 log-probs，再按照 teacher IDs gather，因此梯度会作用到多个 teacher-preferred token，而不仅是学生已经采样出的 token。FSDP 路线默认需要全词表 `log_softmax` 后再 gather；OOM 时可启用 chunked top-k 计算，但源码明确把它作为节省显存的慢路径。[^fsdp-loss-source]

这条路线也有三个关键限制。

第一，Top-k 来自教师，所以它不是 student-top-k reverse KL。官方文档明确指出，current inference server 能返回 sampled token 和 teacher top-k，却不能按任意 student token IDs 查询 teacher scores，因此 current main 没有原生 student-top-k RKL。[^verl-opd-doc]

第二，式子没有在 $S_q$ 内重新归一化。它是完整 FKL 的 partial sum，不保证逐位置非负。current source 会把负值 clamp 到 0，并记录 `teacher_mass`、`student_mass` 与 overlap 等指标。[^distill-loss-source] 如果 teacher mass 长期偏低，应优先检查 $k$、tokenizer、position alignment 和 teacher/student domain mismatch，而不是只调 loss coefficient。

第三，Top-k 在这里同时是通信压缩和目标近似。增大 $k$ 会提高 teacher tail coverage，也会增加 teacher-to-trainer 传输和 student logits gather 成本；减小 $k$ 会让监督更集中，但也可能只覆盖教师分布的一小块高频区域。

### 2.3 K2/K3 不是名字更高级的同一个 KL

current registry 还支持 `mse/k2`、`low_var_kl/k3` 等 sampled estimator。它们可以走 direct-backprop 或 PG 路线，但不能只凭名字解释为“更好的 OPD”。verl 的 KL utility 源码区分 estimator value 与 gradient estimator；一个数值估计在期望上接近 KL，并不自动意味着直接微分这个估计就得到 KL 的正确梯度。[^kl-source]

因此，如果研究目标是上一篇文章讨论的 sampled reverse KL，最清楚的基线仍是 `k1 + use_policy_gradient=true`。direct K2/K3 可以作为有意选择的 surrogate 做消融，但不应因为某个 YAML 默认值是 `k3 + use_policy_gradient=false`，就把它称为标准 OPD。

### 2.4 不要把两条路径交叉使用

`forward_kl_topk + use_policy_gradient=true` 会收到 warning。原因很直接：Top-k FKL 包含多个 teacher-preferred token 的分布信息，而 PG 的 score 只作用于当前 sampled token：

$$
\nabla_\theta L_{\mathrm{PG}}
\propto
-A_t\nabla_\theta\log p_\theta(y_t\mid s_t).
$$

如果把整个 Top-k divergence 当成 $y_t$ 的 advantage，未被采样的 teacher Top-k token 无法获得对应梯度，反而可能错误推动当前 token。正确组合是：

| teacher signal | loss mode | 梯度位置 | 目标语义 |
| --- | --- | --- | --- |
| chosen-token log-prob | `k1` | `use_policy_gradient=true` | sampled reverse-KL PG |
| teacher IDs + top-k log-probs | `forward_kl_topk` | `use_policy_gradient=false` | sparse teacher-top-k FKL |

到这里，我们已经确定了目标、teacher 返回字段和梯度路径。下一步才是问：verl 如何把这些字段从 rollout 端送到 actor loss。

## 3. 第二步：把 teacher 查询变成可对齐的 batch

current unified OPD 的同步主循环可以拆成七步：

1. dataset 给出 prompt，以及可选的 `data_source` 等非张量字段；
2. rollout engine 用当前学生参数生成 response，并保留 rollout log-probs；
3. teacher manager 接收完整的 `prompt + response` token IDs；
4. teacher server 把完整序列当作 prompt，只额外生成一个 dummy token，并返回 prompt-logprobs；
5. agent loop 将 teacher 输出裁剪、padding 到 response 区间，并与 `response_mask` 对齐；
6. actor 重新计算当前学生 log-probs 或 logits，执行 distillation loss；
7. optimizer 更新 actor，再把新权重同步给 rollout engine。

一个容易误解的配置细节是，verl 会把 teacher 的 `prompt_length` 改成学生的 `prompt_length + response_length`，把 teacher `response_length` 改成 1。[^distill-config-source] 这不是让教师续写学生答案，而是借推理服务器的 prompt-logprob API 给已经出现的 token 打分。因此 teacher 的 `max_model_len` 至少要覆盖完整学生上下文再加一个 token。

这一步最常见的 bug 不是 shape 报错，而是 shape 正确但语义错位。至少需要逐 token 检查：

- 第一个被评分 token 对应前一个 prefix 的 next-token distribution，存在位置偏移；
- prompt 部分不能进入 distillation aggregation；
- EOS、padding、被截断 token 与 tool mask 必须使用同一套 response mask；
- sampled 路线中 `teacher_ids[b,t,0]` 应等于对应 response token；
- Top-k 路线中第 $t$ 组 teacher candidates 应由同一个 response prefix 产生；
- sequence parallel/context parallel 后的局部张量需要恢复一致的位置语义再聚合。

Zoey Li 的工程记录中，student 是 response-only shape，teacher 却是 prompt+response shape，曾直接导致错位。[^zoey] current agent loop 已经把 `teacher_ids` 与 `teacher_logprobs` 纳入标准输出字段，但自定义 agent loop、tool loop、collator 或多轮环境时，仍要把这种对齐检查作为首个 batch 的硬断言。[^agent-loop-source]

teacher 请求量也由目标决定。若 batch 有 $B$ 条回答、有效长度为 $T$：

- sampled PG 路线大致传输 $O(BT)$ 个 teacher score；
- teacher-top-k FKL 路线传输 $O(BTk)$ 个 token IDs 与 scores。

vLLM 要求 engine 的 `max_logprobs` 不小于 $k$；current config 会自动补齐未设置值，并在显式值过小时抛错。SGLang 的 top-logprobs 数量则按请求设置。[^distill-config-source][^teacher-manager-source] 这说明“请求完整词表再在 trainer 截断”通常不是好设计。数学目标决定最低必要信息，server API 决定哪类信息能以合理成本取得。

## 4. 第三步：确认 teacher signal 真的进入梯度

数据到了 actor 还不够，还要问它有没有影响参数。可以用下面这张检查表把两条路线分清：

| 问题 | PG reverse-KL | teacher-top-k FKL |
| --- | --- | --- |
| teacher log-prob 是否可微 | 不需要 | 不需要 |
| student 对哪些 token 产生梯度 | sampled response token | teacher Top-k token |
| 是否需要 full logits | 只需 chosen-token log-prob | 通常需要 logits 或 log-softmax gather |
| teacher signal 是否 detach | 作为 advantage detach | teacher distribution 是固定 target |
| silent failure 的典型样子 | advantage 丢失后退化成 task RL | teacher IDs/logprobs 丢失后 FKL 项为零或未调用 |

对 PG 路线，最重要的是确认 `distillation_losses.detach()` 只切断 advantage，不切断用于 score-function 的 student log-prob。对 Top-k 路线，最重要的是确认 student logits 在 teacher IDs 上 gather 后参与 backward。两条路线都应该做一次小 batch 的单独 backward，分别记录 task loss 与 distillation loss 的 gradient norm。

这里也要分清三种 KL 或 log-ratio：

| 名称 | 作用对象 | 目的 |
| --- | --- | --- |
| teacher KL / teacher reward | student 与 teacher | 转移教师能力 |
| rollout/current ratio | behavior policy 与 learner policy | 修正 rollout 陈旧或多 epoch 更新 |
| reference-policy KL | student 与初始/reference policy | 限制相对 reference 漂移 |

官方建议在多数 OPD 实验中关闭普通 reference KL：[^verl-opd-doc]

```yaml
actor_rollout_ref.actor.use_kl_loss: false
algorithm.use_kl_in_reward: false
```

原因不是 reference KL 在理论上永远错误，而是它会引入第三个目标：学生一边被 teacher 拉动，一边又被 reference policy 拉回。若确实保留，需要把 reference KL 系数、方向和 OPD teacher loss 放在同一张消融表里解释。

## 5. 第四步：在单教师闭环上加入任务奖励与多教师

当 `use_task_rewards=true` 时，current loss 实现不是把 task reward 与 K1 reward 先混成一条 advantage，而是先计算普通 PPO/GRPO task policy loss，再加入带系数的 distillation loss：

$$
L
=
L_{\mathrm{task}}
+
\lambda_{\mathrm{distill}}L_{\mathrm{OPD}}.
$$

对于 PG OPD，`distillation_ppo_loss` 会分别形成 task policy term 与 detached OPD advantage term，最后在 scalar loss 层组合。[^distill-loss-source] 这种实现与 KDRL 的“知识模仿 + 自主探索”动机一致，但不自动包含 KDRL 中额外研究的 reward-guided selection 或过滤策略。[^kdrl]

工程上不能只看总 loss。至少要同时记录：

- `actor/pg_loss`；
- `actor/distillation/loss`；
- 两项乘系数后的量级；
- task 与 distillation 各自的 gradient norm；
- 如果成本允许，再记录两项梯度 cosine。

否则，task accuracy 上升可能来自纯 RL，distillation loss 下降也可能伴随 task reward 被压制。

current MOPD 则是在 teacher routing 层扩展，而不是在 token 层做 mixture。它通过样本顶层 `non_tensor_batch` 的字段路由，默认字段是 `data_source`；每条样本只选一个教师。[^verl-opd-doc]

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

这种设计适合“数学样本给数学教师、代码样本给代码教师”的静态领域划分。它不能自动处理“一条样本同时需要数学和代码教师”的 token-level ensemble，也不会根据 entropy 或教师置信度动态换老师。

多教师还有一个硬约束：每个 teacher replica 的 GPU 数为

$$
w_i
=
\mathrm{TP}_i\times\mathrm{DP}_i\times\mathrm{PP}_i.
$$

teacher pool 需要满足：

$$
n_{\mathrm{gpus/node}}\times n_{\mathrm{nodes}}
=
\sum_i n_{\mathrm{replica},i}w_i.
$$

current config 会检查总数，也会检查 replica 的连续 GPU bundle 是否跨过不合适的节点边界。[^distill-config-source] 实际规划时，应先按 replica world size 切块，再反推 node pool，而不是最后凑一个总 GPU 数。

还要注意两个配置陷阱。第一，多教师时不要保留默认键名 `teacher_model` 再添加其他教师，因为 current YAML 解析会弹出默认 entry，导致第一个教师被静默忽略。[^distill-yaml-source] 第二，dataset 必须 shuffle；如果多个 parquet 简单串接，训练顺序长时间只出现单一 `data_source`，教师池会形成阶段性热点，学生也会遭遇不必要的领域顺序效应。

## 6. 第五步：再讨论同步、异步与版本边界

把异步放到这里讲，是因为它不是 OPD 的第一性定义，而是在目标、数据、梯度都明确之后，为了解决系统吞吐而引入的调度变化。

OPD 一个同步 step 至少包含 student rollout、teacher scoring、actor update 和 weight sync。严格串行时，总耗时近似为：

$$
T_{\mathrm{step}}
\approx
T_{\mathrm{rollout}}
+T_{\mathrm{teacher}}
+T_{\mathrm{update}}
+T_{\mathrm{sync}}.
$$

不同文档里的 OPD 版本容易混淆，建议先按这张表定位：

| 路线 | 主要入口 | teacher signal | 调度语义 | 使用建议 |
| --- | --- | --- | --- | --- |
| current unified OPD | `verl.trainer.main_ppo` + `distillation.*` | chosen-token 或 teacher top-k | 主训练循环同步收集 rollout 与 teacher scores | 当前首选入口 |
| historical async GKD | `recipe.gkd.main_gkd` | teacher top-k FKL | zero/one/two-step-off pipeline | 需要 pin `v0.7.0` 复现 |
| current fully-async OPD | `verl.experimental.fully_async_policy.fully_async_main` | E2E 覆盖 k1 PG 与 MOPD | Rollouter/Trainer 解耦，显式 staleness | 可做固定 commit 的实验性验证 |

current unified OPD 中，teacher server 可以异步处理请求，但主训练迭代仍要在当前 batch 的 rollout 与 teacher scores 都收集完成后更新 actor。[^verl-opd-doc] historical async GKD recipe 则是另一套实现：独立 rollout GPU 池、外部 ZMQ teacher service、Megatron actor，以及 `one_step_off` / `two_step_off` scheduler。它在 `v0.7.0/recipe/gkd` 中可核验，但不是 current `distillation.teacher_models.*` 的配置子集。[^legacy-async][^legacy-tag]

current fully-async trainer 将 Rollouter、MessageQueue、Trainer 与 ParameterSynchronizer 解耦，通过 `staleness_threshold`、`trigger_parameter_sync_step` 和 `partial_rollout` 控制生产者与消费者的速度差。[^fully-async] 当前仓库的专项 E2E 脚本已经组合了 `fully_async_main`、multi-teacher、k1 PG OPD、Megatron 与 vLLM，说明 OPD 支持不是概念性设想。[^fully-async-opd-test] 但它仍在 experimental 路径下，适合从官方脚本和固定 commit 出发做实验，不宜把 generic fully-async 文档中的吞吐数字直接当作 OPD 质量结论。

异步真正改变的是 rollout policy 与 learner policy 的时间关系。当第 $i$ 批样本来自 $\theta_{i-1}$ 或更早参数，而 learner 已经位于 $\theta_i$，teacher score 仍是固定序列在固定教师下的有效分数，陈旧的是生成该序列的学生行为分布。此时需要保存正确的 rollout log-probs，并在 learner 端处理 current/behavior ratio。

理想 token-level importance weight 为：

$$
w_t
=
\frac{p_\theta(y_t\mid s_t)}
{\mu(y_t\mid s_t)}.
$$

current distillation PG 路线会把可选的 `rollout_is_weights` 传入 policy loss。[^distill-loss-source] 但真实系统还会叠加 PPO clipping、截断 importance sampling、序列级或 token 级归一化。随着 staleness 增大，少量 ratio 可能主导梯度，有效样本量下降。因此至少要记录：

$$
\mathrm{ESS}
=
\frac{(\sum_j w_j)^2}{\sum_j w_j^2},
$$

以及 ratio 的 P50/P95/P99、被 clip token 比例、不同陈旧步数的 ESS。只有吞吐上升而 ESS 快速下降，往往只是更快地产生低价值样本。

## 7. 理论篇中的方法在 verl 落地到哪里

沿着前面的链条，可以更清楚地判断哪些理论选择已经是 current verl 的内置能力，哪些需要改 teacher protocol、batch schema 或 scheduler：

| 理论或算法选择 | current verl 原生状态 | 需要关注的实现边界 |
| --- | --- | --- |
| Full-vocabulary RKL | 未提供标准 recipe | teacher server 不回传 full vocab，通信和训练成本过高 |
| chosen-token RKL reward | 已提供 | `loss_mode=k1` + `use_policy_gradient=true` |
| teacher-top-k FKL | 已提供 | `forward_kl_topk` + direct backprop |
| student-top-k RKL | 未提供 | server 缺少按 student arbitrary IDs gather teacher scores 的接口 |
| Top-k 作为 vOPD baseline | 未提供 | 现有 Top-k 是主 FKL loss，不是 action-independent baseline |
| K2/K3 sampled surrogate | 已提供 | 可 direct/PG，但梯度含义需按计算图解释 |
| task reward + OPD | 已提供 | 两个 policy terms 在 scalar loss 层组合 |
| 多教师 OPD | 已提供 | 样本级静态 routing，不是 token-level mixture |
| historical one/two-step sparse GKD | 旧 recipe 提供 | 应 pin `v0.7.0`，不要套 current config |
| fully-async PG OPD | 实验性提供 | current E2E 脚本覆盖 k1 + MOPD |
| vOPD 控制变量 | 未内置 | 需要额外 baseline 计算与 detached advantage 改造[^vopd] |
| Lightning OPD / 2.0 | 未内置 | 需要离线 replay、teacher score cache 与跨教师残差化 |
| TrOPD / TIP | 未内置 | 需要 trust-region 或 entropy/disagreement token mask[^tropd][^tip] |

这个表也解释了一个核心误会：**在 verl 中，“是否使用 Top-k”和“KL 放在 loss 还是 reward”不是同一个开关。**当前 Top-k 实际选择了 teacher-support forward KL 和 direct-backprop 数据路径；sampled reverse KL 则选择 chosen-token 和 PG 路径。如果要研究 student-top-k RKL 或 Top-k control-variate baseline，需要新增算法与 teacher query protocol，而不是只改一个 `topk` 数值。

## 8. 实验应按实现链条分阶段验证

首轮实验不要同时改变系统和算法。建议先在 current unified OPD 的同步主循环里完成四组等预算基线：

| 组别 | 目标 | 关键配置 | 用途 |
| --- | --- | --- | --- |
| A | task RL only | `distillation.enabled=false` | 判断无教师基线 |
| B | pure PG OPD | `k1`, PG=true, task=false | 验证 sampled RKL 路线 |
| C | pure sparse GKD | `forward_kl_topk`, PG=false, task=false | 验证 teacher-top-k FKL 路线 |
| D | RL + OPD | B 或 C + task=true | 检查自主探索与模仿的互补或冲突 |

四组应固定 prompt 集、student 初始化、rollout 数、最大 token budget、sampling temperature 与 evaluator。不能只固定训练 step，因为 teacher-top-k 与 chosen-token 的单步吞吐不同；更公平的比较至少同时报告 wall-clock、student training FLOPs、teacher inference tokens 与 teacher-to-trainer bytes。

在同步结果稳定后，再引入 multi-teacher 或 fully async。否则，算法目标变化、教师路由错误和策略陈旧会同时出现，难以定位差异。

必须报告的指标可以按链条分组：

| 环节 | 指标 |
| --- | --- |
| 任务层面 | accuracy、pass@$k$、avg@$k$、格式正确率、response length、OOD benchmark |
| 蒸馏层面 | distillation loss mean/abs/P95/P99、teacher/student mass、top-k overlap、teacher-token advantage、不同位置 KL |
| 优化层面 | task/distillation loss、各自 gradient norm、clip fraction、entropy、ratio 分位数、ESS |
| 系统层面 | rollout、teacher、update、weight sync、queue wait 时间占比，GPU utilization/MFU，teacher QPS，host-to-device bytes，peak memory |

Rethinking OPD 的结果提示，高概率 token overlap 与 teacher 是否提供学生未见能力，比单看教师 benchmark 分数更能解释 OPD 成败。[^rethink] 因此，teacher selection 阶段应先用少量 student rollouts 统计 overlap、teacher mass 与 K1 tail，再决定 teacher 与 $k$。

建议的消融顺序是：

1. **计算图**：K1 PG 对比 direct K2/K3，确认 loss choice 本身；
2. **支撑集**：teacher-top-k 的 $k\in\{16,32,64,128\}$，同时报告 teacher mass；
3. **任务融合**：$\lambda_{\mathrm{distill}}$ 与 task reward on/off；
4. **教师关系**：同家族不同尺寸、跨家族但同 tokenizer、不同领域教师；
5. **路由**：single teacher 对比 sample-routed MOPD；
6. **调度**：sync、有限 staleness、fully async，并使用相同 loss 与数据；
7. **校正**：rollout correction、clip range、staleness threshold 的联合消融。

这个顺序先回答“更新方向是否正确”，再回答“系统能否更快地产生同类更新”。

## 9. 运行前与运行中的审计清单

### 9.1 启动前

- 固定 verl commit，保存 `pip freeze`、vLLM/SGLang 版本和完整 resolved Hydra config；文档默认值、dataclass 默认值与示例脚本可能随提交变化；
- teacher 与 student 必须共享 tokenizer/vocab；此外还应核验 chat template、BOS/EOS 和 tool-call serialization，而不仅是词表长度；
- 确保 teacher `max_model_len >= prompt + response + 1`；
- Top-k 路线检查 vLLM `max_logprobs >= k`；
- 多教师按 replica world size 验证 GPU 总数和节点边界，并给 dataset shuffle；
- 关闭非预期 reference KL，显式设置 `loss_mode`、`use_policy_gradient` 与 `use_task_rewards`。

### 9.2 首个 batch 的硬断言

- 打印或保存一条样本的 prompt IDs、response IDs、teacher IDs 与 mask；
- 检查每个有效 response token 都有有限 teacher log-prob；
- sampled 路线断言 teacher tensor 最后一维为 1，Top-k 路线断言为 $k$；
- 在 actor loss 入口断言 teacher fields 存在，不允许缺失时退化为普通 PPO；
- 分别对 task loss 和 distillation loss 做一次 backward，确认 distillation gradient norm 非零；
- 用极小词表 toy distribution 手算一个位置，验证符号方向：teacher 更偏好的 sampled token 应得到正 advantage。

### 9.3 训练中的异常模式

| 现象 | 优先检查 |
| --- | --- |
| task accuracy 上升但 distill loss 不变 | OPD loss 是否真正进入 worker，teacher fields 是否在 batch 筛选中丢失 |
| K1 loss 重尾、grad norm 尖峰 | token 错位、teacher/student 风格失配、log-prob clamp、TrOPD/vOPD 类稳健化需求 |
| top-k partial loss 经常为负后被 clamp | teacher mass 太低、$k$ 太小、分布或位置对齐错误 |
| teacher GPU 空闲但 actor 等待 | 请求 batching、route 热点、CPU serialization 或网络瓶颈 |
| fully async 吞吐高但质量下降 | staleness、importance ratio tail、clip fraction、ESS 与 weight sync 频率 |
| MOPD 只有一个 teacher 有流量 | `teacher_key` 值不匹配、未 shuffle、默认 `teacher_model` entry 被弹出 |

## 10. 对 verl OPD 设计的评价

current verl 的优点，是把 OPD 作为标准 PPO trainer 的一等分支：teacher pool、agent loop、actor loss 和 metrics 有统一配置，PG OPD 还能复用 old log-prob、PPO clipping 与 rollout correction。对工程团队而言，这比维护一套完全独立的蒸馏 trainer 更容易与 reward model、GRPO、multi-turn rollout 和多种并行后端组合。

它的限制也来自这种统一。Top-k FKL 受 inference server 返回接口约束；PG OPD 继承 PPO surrogate 的 clipping 与陈旧性问题；多教师仍是静态 sample routing；新论文提出的 token selection、control variate 与离线 replay 需要改变的不只是 loss registry，还包括 teacher query、batch schema 或调度层。

因此，在 verl 中扩展新 OPD 方法时，最稳妥的模块边界是：

1. **目标定义**：新增 estimator、baseline 或 token mask；
2. **teacher protocol**：声明必须返回 chosen token、teacher top-k、student-query IDs 还是额外 value；
3. **batch contract**：给每个字段定义 shape、位置语义和 mask；
4. **gradient contract**：明确哪些量 detach，哪些量参与 student backward；
5. **scheduler contract**：记录 behavior-policy version、teacher version 与 correction；
6. **metrics contract**：为 silent degradation 设置不可绕过的断言和可观测量。

这六层比“再加一种 `loss_mode`”更接近一个可复现算法实现。

## 11. 结论

理论篇的问题是“反向 KL 应怎样估计”；工程篇的问题是“这个估计是否沿正确的数据与梯度路径完成”。current verl 给出了两条清晰但不同的主线：teacher-top-k FKL 使用 sparse-support target 直接反传，chosen-token RKL 使用 detached K1 reward 进入 PG surrogate。Top-k、loss 与 reward 在这里不是三个可任意组合的独立按钮，而是受 teacher API 和计算图共同约束的实现族。

异步化也不只是把几个服务并发运行。它把严格 on-policy 性质转换为可测量的 staleness、importance ratio 和有效样本量问题。historical async GKD recipe 证明了流水线重叠的系统价值，current fully-async OPD 则把这种能力带回统一框架，但算法质量必须与吞吐分开验证。

如果只保留一条实践原则，应当是：**先用逐 token 对齐、非零梯度和 loss-path 测试证明 OPD 确实发生，再讨论 Top-k、teacher 规模或 fully async 的收益。**否则，一个运行稳定、曲线向上的实验，也可能只是在训练另一个算法。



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
