---
title: "OPD 中的反向 KL 如何计算：从完整目标到 Reward、Top-k 与离线轨迹"
description: "按照目标选择、词表期望估计、训练前缀来源与教师信号可靠性四个层次，系统梳理 Full-RKL、sampled reward、Top-k、vOPD、Lightning OPD、TrOPD 与 KAT。"
date: "2026-08-08"
category: "LLM 研究"
series: "On-Policy Distillation"
status: "polished"
tags: ["OPD", "知识蒸馏", "KL 散度", "策略梯度", "Top-k", "方差缩减"]
source: "基于《OPD 实现细节拆解》及相关论文调研"
featured: false
draft: false
---

## 摘要

这篇文章是对某乎文章[^zhihu-note]的学习笔记的整理，同时加入了一些我个人的思考。本文围绕三个主要的研究问题按照下面的方法树组织全文：

```text
首先选择蒸馏目标
└── Reverse KL
    ├── 怎样计算词表期望？
    │   ├── Full-vocabulary RKL：精确求和，低方差、高成本
    │   ├── Sampled-token reward：固定前缀下无偏估计，低成本、高方差
    │   │   └── vOPD：为 sampled reward 增加控制变量，降低方差
    │   └── Top-k RKL：截断求和，成本和方差居中，但通常有偏
    │
    ├── 怎样获得训练前缀？
    │   ├── Standard online OPD：持续从当前学生生成
    │   └── Lightning OPD：固定 SFT reference replay，取消在线教师
    │       └── Lightning OPD 2.0：跨教师时去除重复风格分歧
    │
    └── 教师 reward 是否始终可靠？
        ├── Rethinking OPD：检查思维模式、教师新增能力和头部 overlap
        ├── TrOPD：处理严重师生失配和异常 reward
        └── KAT：处理低 KL 但已经失效的错误前缀
```

这棵树同时给出了本文的核心结论：**sampled reward 不是对 KL 目标的修改，而是对反向 KL 及其梯度的 Monte Carlo 估计；Top-k 主损失通常改变局部目标；Lightning OPD 近似在线状态分布；Lightning OPD 2.0、TrOPD 与 KAT 则开始修改或筛选教师监督。**

## 1. 首先选择蒸馏目标

### 1.1 OPD 为什么从学生轨迹出发

传统序列级蒸馏通常由教师生成一批静态答案，再用最大似然训练学生。训练时，学生看到的是教师访问过的前缀；推理时，它却必须继续处理自己生成的前缀。一处早期错误会改变后续状态，这种训练与推理状态分布不一致通常被称为 exposure bias。

GKD 将蒸馏数据扩展到学生自生成序列，并允许混合教师数据、学生数据以及不同散度，由此建立了现代 OPD 的基本框架。[^gkd] MiniLLM 则从生成模型蒸馏出发，采用反向 KL 并将其转写为策略优化问题。[^minillm]

设提示为 $x$，学生回答为 $y=(y_1,\ldots,y_T)$，第 $t$ 步前缀为

$$
s_t=(x,y_{<t}).
$$

学生与教师在该前缀上的下一 token 分布分别记为

$$
p_\theta(v\mid s_t),
\qquad
q(v\mid s_t),
\qquad
v\in\mathcal V.
$$

OPD 的“on-policy”首先说明**前缀从哪里来**：理想情况下，前缀来自当前学生 $p_\theta$。至于在这个前缀上怎样计算师生分布差异，是下一层问题。

### 1.2 为什么常用反向 KL

固定前缀 $s_t$ 后，token 级反向 KL 为

$$
D_{\mathrm{KL}}(p_\theta\|q)
=
\sum_{v\in\mathcal V}
p_\theta(v\mid s_t)
\log\frac{p_\theta(v\mid s_t)}{q(v\mid s_t)}.
$$

它也可以写成学生分布下的期望：

$$
D_{\mathrm{KL}}(p_\theta\|q)
=
\mathbb E_{a\sim p_\theta(\cdot\mid s_t)}
\left[
\log p_\theta(a\mid s_t)-\log q(a\mid s_t)
\right].
$$

反向 KL 的权重来自学生自身，因此主要纠正学生当前真正考虑、也更可能采样到的 token。这与学生生成轨迹上的 on-policy 训练天然匹配，也避免为了覆盖教师所有低概率模式而承担完整的 mode-covering 压力。（KL和RKL的关系与区别）

但反向 KL 不是所有蒸馏任务的绝对最优目标。教师高熵、学生容量不足或任务要求保留多种合理表达时，forward KL、Jensen--Shannon divergence 或混合目标可能更合适。GKD 将散度选择视为框架变量；Entropy-Aware OPD 则在教师高熵位置混入 forward KL，以缓解纯 RKL 的模式收缩和不稳定监督。[^entropy-opd]

因此，本文后续的“Full、sampled、Top-k 哪个更好”都有一个前提：**我们已经决定把局部反向 KL 作为参考目标。**

## 2. 怎样计算词表期望

固定前缀后，反向 KL 是对整个词表的期望。Full-vocabulary、sampled token 与 Top-k 的差异，首先是计算这个期望的方法不同。

| 路线 | 如何计算 | 与局部 RKL 的关系 | 主要交换 |
| --- | --- | --- | --- |
| Full-vocabulary RKL | 枚举所有 token | 精确 | 计算、显存和通信最高 |
| Sampled-token reward | 从学生分布抽取一个 token | 固定前缀、on-policy 采样且正确 PG 实现时，局部梯度无偏 | 成本最低，方差最高 |
| Top-k RKL | 只计算头部候选 | 通常有偏 | 成本和方差居中 |
| Sampled reward + Top-k baseline | 采样产生主梯度，Top-k 估计平均 reward | 主梯度可保持无偏 | 兼顾低成本与降方差 |

### 2.1 Full-vocabulary RKL：精确局部期望

如果能够取得师生完整 logits，最直接的方法是

$$
L_{\mathrm{full}}(s_t)
=
\sum_{v\in\mathcal V}
p_\theta(v\mid s_t)
\log\frac{p_\theta(v\mid s_t)}{q(v\mid s_t)}.
$$

它在固定前缀上消除了 action 维度的采样方差。但若批量大小为 $B$、回答长度为 $T$、词表大小为 $|\mathcal V|$，token 分布规模为 $B\times T\times|\mathcal V|$。对于数万 token 的长 CoT 和十万级词表，教师 logits 传输、学生激活保存和全词表反向传播都会成为瓶颈。[^vopd]

这里需要区分教师前向计算与训练计算图。教师内部通常仍需产生归一化分布，但远程服务可以只返回被采样 token 或 Top-k 的 log-prob；学生也可以只对这些 token 执行策略梯度式反传。节约主要发生在传输、存储、激活和 backward token 数量上。

### 2.2 Sampled-token reward：估计 KL，而不是修改 KL

令单 token cost 与 reward 分别为

$$
c(a,s_t)
=
\log p_\theta(a\mid s_t)-\log q(a\mid s_t),
$$

$$
r(a,s_t)
=
-c(a,s_t)
=
\log q(a\mid s_t)-\log p_\theta(a\mid s_t).
$$

若 $a\sim p_\theta(\cdot\mid s_t)$，则

$$
\mathbb E_{a\sim p_\theta}[r(a,s_t)]
=
-D_{\mathrm{KL}}(p_\theta\|q).
$$

因此，一个 sampled reward 只是负反向 KL 被积项的一次随机观测。多次独立采样的平均值会逼近负反向 KL。它的提出动机不是“KL 不够好”，而是完整词表求和太昂贵，而 RKL 恰好允许从学生分布做 Monte Carlo 估计。

为什么它被称为 reward，而不是 sampled loss？因为 action 本身由 $p_\theta$ 采样。而 reward 的称呼因为它复用了 GRPO 的框架。反向 KL 的局部梯度为

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}(p_\theta\|q)
&=
\mathbb E_{a\sim p_\theta}
\left[
(c(a,s_t)+1)\nabla_\theta\log p_\theta(a\mid s_t)
\right]\\
&=
\mathbb E_{a\sim p_\theta}
\left[
c(a,s_t)\nabla_\theta\log p_\theta(a\mid s_t)
\right].
\end{aligned}
$$

第二个等号利用了

$$
\mathbb E_{a\sim p_\theta}
[\nabla_\theta\log p_\theta(a\mid s_t)]
=0.
$$

所以单样本无偏梯度估计可以写成

$$
\widehat g(a)
=
-r(a,s_t)
\nabla_\theta\log p_\theta(a\mid s_t).
$$

#### “梯度无偏”究竟是什么意思

这里的“无偏”不是说一次采样得到的梯度就等于完整词表梯度，更不是说一次更新一定朝着更优模型前进。

它是一个关于**重复采样平均值**的陈述。固定前缀 $s_t$，把完整词表反向 KL 的精确梯度记为 $g_{\mathrm{full}}(s_t)$。若从学生分布采样 $a$ 后得到随机梯度 $\widehat g(a,s_t)$，无偏指的是

$$
\mathbb E_{a\sim p_\theta(\cdot\mid s_t)}
\left[\widehat g(a,s_t)\mid s_t\right]
=
g_{\mathrm{full}}(s_t).
$$

直观上，Full-RKL 会把词表中每个 token 的梯度方向按 $p_\theta(v\mid s_t)$ 加权后一次性求和；sampled PG 每次只保留一个 token 的方向，但概率较高的 token 会更频繁地被抽中。重复足够多次后，各 token 的出现频率趋近于 $p_\theta$，平均梯度便恢复同一个完整词表加权和。因此，采样没有系统性地把梯度推向某个错误方向，只是让每个 batch 围绕精确梯度波动。

这也解释了“无偏但高方差”：单次 $\widehat g$ 可能与 $g_{\mathrm{full}}$ 相差很大，尤其当教师给采样 token 的概率很低时；增加独立样本、扩大 batch 或加入 action-independent baseline 可以降低波动，却不是在修正一个系统性偏移。无偏描述的是平均位置，方差描述的是单次结果离这个平均位置有多远。

这个结论成立需要同时满足以下条件：

1. token 确实从当前学生 $p_\theta(\cdot\mid s_t)$ 采样；若来自旧策略或其他行为策略，需要使用正确的 importance ratio；
2. $-r(a,s_t)$ 作为停止梯度的系数乘在 $\nabla_\theta\log p_\theta(a\mid s_t)$ 上，即采用 score-function / policy-gradient 计算图；
3. 教师分布 $q$ 对学生参数 $\theta$ 视为固定；
4. 若声称严格无偏，不能再随意加入 PPO clipping、reward clipping、Top-k 截断、不正确的 self-normalized importance sampling 或依赖当前 action 的 baseline。这些操作可能为了稳定性主动引入偏差。

其中第二点最容易写错。正确的 PG 写法需要用停止梯度的 cost 或 reward 去**加权** score；下文的普通 loss 写法恰好漏掉了这一权重。

因此，本文所说的“无偏”严格限定为：**给定一个固定前缀时，对下一 token action 的局部 RKL 梯度无偏。**它不自动证明有限 batch 的梯度准确，也不自动证明只使用逐 token 即时 reward 时，整条自回归序列的梯度仍然完整；后一个边界将在 3.1 节讨论。

这正是 Policy Gradient 的形式：模型采样 action，获得标量 reward，再用它加权 action 的 log-prob 梯度。`reward` 这个名称来自优化器接口，不表示 KL 已经变成另一个目标。Thinking Machines 的实现便采用 sampled-token 对数概率差和 importance-sampling loss，并明确未在实验中使用 Top-k logit distillation。[^tml-opd]

对应的常见错误实现是把单样本

```python
loss = student_sampled_logp - teacher_sampled_logp
```

当作普通监督 loss 直接反传。此时得到的只是 $\nabla_\theta\log p_\theta(a\mid s_t)$，它对学生采样取期望为零；计算图没有处理“token 也由学生策略采样”这一事实，因而不是所需的 KL 梯度。Tang 与 Munos 对这类 KL 梯度实现错误及序列结构遗漏作了专门分析。[^kl-pitfalls]

Sampled-token reward 的额外收益包括：只需教师返回 chosen-token log-prob；可以复用 PPO 等 RL 基础设施；也容易和任务正确性、格式、安全或长度奖励组合。但一旦加入其他 reward，目标就不再是纯 RKL 蒸馏。

### 2.3 KL in Loss 与 KL in Advantage 为什么会等价

琵琶流离的笔记关注一个更具体的计算图问题：在完整词表上，直接反向 KL Loss 与把逐 token 信号塞进 Advantage 是否等价？[^zhihu-note]

记 $p_v=p_\theta(v\mid s_t)$、$q_v=q(v\mid s_t)$。直接反向 KL 的梯度为

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}(p\|q)
&=
\sum_v p_v
(\log p_v-\log q_v+1)
\nabla_\theta\log p_v\\
&=
\sum_v p_v
(\log p_v-\log q_v)
\nabla_\theta\log p_v,
\end{aligned}
$$

因为

$$
\sum_v p_v\nabla_\theta\log p_v
=
\nabla_\theta\sum_v p_v
=0.
$$

若行为策略为 $p_{\mathrm{old}}$，全词表 PG surrogate 可写为

$$
L_{\mathrm{PG}}(\theta)
=
-\sum_v p_{\mathrm{old}}(v)
\frac{p_\theta(v)}{p_{\mathrm{old}}(v)}
\operatorname{sg}\!\left[
\log q(v)-\log p_{\mathrm{old}}(v)
\right].
$$

在 $\theta=\theta_{\mathrm{old}}$ 处，它与直接 RKL 具有相同局部梯度。这个等价需要：固定前缀、完整词表、advantage detach、在行为策略参数点比较，且没有 PPO clipping、advantage normalization 或多轮离策略更新。

所以 Loss 与 Advantage 不是两种不同蒸馏目标；在上述条件下，它们是同一个局部 RKL 梯度的两种实现。

### 2.4 Top-k RKL：在 Full 与 sampled 之间截断求和

设 $S\subset\mathcal V$ 为 Top-k 集合，并记

$$
Z_p=\sum_{v\in S}p_v,
\qquad
Z_q=\sum_{v\in S}q_v.
$$

“Top-k KL”并不是唯一目标，至少需要区分三种写法。

#### 未归一化局部和

$$
L_{\mathrm{partial}}
=
\sum_{v\in S}p_v\log\frac{p_v}{q_v}.
$$

它不是合法概率分布之间的 KL，也不保证非负。令 $\bar p_v=p_v/Z_p$、$\bar q_v=q_v/Z_q$，则

$$
L_{\mathrm{partial}}
=
Z_p
\left[
D_{\mathrm{KL}}(\bar p\|\bar q)
+\log\frac{Z_p}{Z_q}
\right].
$$

它同时改变集合内部相对分布与集合总质量。某些实现可能通过减小 $Z_p$ 把概率移向未监督尾部；原知乎笔记的 tail leakage 直觉主要适用于这一类未归一化截断，不能外推到所有 Top-k 方法。[^zhihu-note]

#### 条件 Top-k KL

$$
L_{\mathrm{conditional}}
=
D_{\mathrm{KL}}(\bar p\|\bar q)
=
\sum_{v\in S}
\frac{p_v}{Z_p}
\log
\frac{p_v/Z_p}{q_v/Z_q}.
$$

这是合法且非负的 KL，但只比较“已知 token 落在 $S$ 内”时的条件分布，忽略 $Z_p$ 与 $Z_q$ 是否相等，因此仍是完整 RKL 的有偏近似。Rethinking OPD 使用的是这类归一化子集 KL，而不是未归一化局部和。[^rethink-opd]

#### 尾部聚合桶

$$
\begin{aligned}
L_{\mathrm{bucket}}
&=
\sum_{v\in S}p_v\log\frac{p_v}{q_v}\\
&\quad+
(1-Z_p)
\log\frac{1-Z_p}{1-Z_q}.
\end{aligned}
$$

它把尾部合并为一个额外事件，保留支撑集总质量信息，但不假装知道尾部内部结构。

Top-k 的优点是每个位置同时监督多个高概率候选，单步信号比 sampled token 更密集，结果更确定，也方便分析师生 Top-k overlap、熵差和头部质量。代价是支撑集选择与截断偏差。Student Top-k、teacher Top-k、交集和并集回答的并不是同一个问题。

### 2.5 vOPD：直接改进 sampled reward 的方差

Sampled-token OPD 的主要问题不是偏差，而是方差。若教师对学生采样 token 给出极低概率，$\log q(a)-\log p(a)$ 会形成重尾负 reward，少数 token 可能支配整个 batch。

vOPD 将标准控制变量引入 sampled-token OPD。当前状态的平均 reward 有闭式形式：

$$
b(s_t)
=
\mathbb E_{a\sim p_\theta}[r(a,s_t)]
=
-D_{\mathrm{KL}}(p_\theta\|q).
$$

于是 advantage 为

$$
A(a,s_t)
=
r(a,s_t)-b(s_t)
=
r(a,s_t)+D_{\mathrm{KL}}(p_\theta\|q).
$$

因为 $b(s_t)$ 不依赖当前采样 action，并且停止梯度，所以减去它不改变期望梯度，却可以降低方差。vOPD 还可以只用 Top-k 近似 baseline：主梯度仍由 sampled token 给出，Top-k 误差只影响降方差质量，而不会把主目标直接换成 Top-k KL。[^vopd]

这与 Lightning OPD 2.0 的“风格残差”不同：vOPD baseline 与 action 无关，目标是不改变期望梯度；2.0 的修正依赖 token identity，主动改变有效 reward。

### 2.6 第一条分支小结

| 方法 | 直接基线 | 解决的问题 | 是否改变局部 RKL |
| --- | --- | --- | --- |
| Full-vocabulary RKL | RKL 定义 | 需要精确、低方差监督 | 否，精确计算 |
| Sampled-token reward | Full RKL 的期望形式 | Full 保存、通信和反传太贵 | 否；满足 2.2 节条件时，固定前缀上的局部梯度无偏 |
| Top-k RKL | Full RKL / sampled OPD | Full 太贵，sampled 太噪 | 通常改变，引入截断偏差 |
| vOPD | Sampled-token OPD | reward 重尾、梯度方差大 | 否，理想条件下只降方差 |

## 3. 怎样获得训练前缀

第二条分支不再讨论词表上怎样求和，而是讨论 $s_t$ 从哪个策略分布产生。两个方法即使使用完全相同的 sampled reward，只要前缀来源不同，也在优化不同的数据分布。

### 3.1 Standard online OPD：持续刷新学生访问的状态

标准 OPD 每轮从当前或近期学生策略生成回答：

$$
y\sim p_\theta(\cdot\mid x).
$$

教师随后在这些学生访问的前缀上计算 token log-prob。其理想化目标为

$$
J_{\mathrm{online}}(\theta)
=
\mathbb E_{x\sim\mathcal D,\,y\sim p_\theta}
\left[
\sum_t r(y_t,s_t)
\right].
$$

这种持续刷新可以减少状态分布失配，让教师评价学生真正会进入的错误前缀。代价是 rollout、教师 scoring 与学生训练紧密耦合，通常需要持续运行教师推理服务。

还要注意，前文的 Full / sampled 等价性只讨论固定 $s_t$ 上的局部 action 梯度。完整序列目标还涉及早期 action 如何改变未来前缀。若实现只使用同位置即时 reward，它可能忽略一部分跨时间 credit assignment；不能把“局部无偏”直接升级成“整个序列梯度完全无偏”。[^kl-pitfalls]

### 3.2 Lightning OPD：固定 SFT reference replay

Lightning OPD 针对标准 online OPD 的系统瓶颈：训练期间必须持续部署教师，并反复对新 rollout 评分。它没有修改 sampled-token reward，而是把在线变化的状态分布近似为固定 SFT reference replay。[^lightning-opd]

其流程为：

1. 教师 $\pi_T$ 生成 SFT 示范，基础模型训练得到参考策略 $\pi_R$。
2. 从 $\pi_R$ 为 OPD prompts 一次性采集回答。
3. 教师对这些固定回答的每个 realized token 计算 $\log\pi_T(a_t\mid s_t)$ 并缓存。
4. 学生从 $\pi_R$ 初始化，只读取离线 replay 和教师分数训练，不再运行教师服务器。

它仍采用

$$
A_t(\theta)
=
\log\pi_T(a_t\mid s_t)
-\log\pi_\theta(a_t\mid s_t).
$$

但训练分布从

$$
x\sim\pi_\theta
$$

变成

$$
x\sim\pi_R.
$$

从重要性采样看，在线梯度应包含轨迹比率

$$
w(x;\theta)
=
\frac{\pi_\theta(x)}{\pi_R(x)}.
$$

Lightning OPD 将其近似为 $w=1$。所以它在训练阶段并非每一步严格 on-policy，而是使用初始化附近的固定、近 on-policy replay。

论文提出 **teacher consistency**：生成 SFT 示范的教师与 OPD scoring 教师应为同一个模型。在这一条件下，作者证明离线与在线 OPD 共享最优点、梯度差异有界，固定 replay 还形成限制策略漂移的隐式正则。作者报告 Qwen3-8B-Base 在 AIME 2024 达到 69.9%，成本为 30 GPU 小时，相对标准 OPD 约 4 倍加速。[^lightning-opd]

它的主要收益是解除学生训练与教师服务的并行部署，缓存分数可重复使用，MoE 教师也不必与学生共同驻留。主要风险是 replay 逐渐离策略、无法覆盖新前缀，并强依赖已知 SFT 数据来源。论文尚未验证多轮 agent、工具调用和开放式指令跟随；更换教师还可能要求重新生成 SFT 数据。[^lightning-opd]

### 3.3 Lightning OPD 2.0：跨教师时修改缓存 reward

现实中的 SFT 数据可能来自多个未知模型，也可能希望 SFT 使用一个教师、OPD 再换成更强教师。Lightning OPD 2.0 研究 cross-teacher 场景，即 SFT 数据生成器 $\pi_G$ 与 OPD 教师 $\pi_T$ 不同。[^lightning-opd2]

在固定 replay 中，参考策略与新教师对同一 realized token 评分：

$$
\ell^R_{it}=\log\pi_R(y_{it}\mid h_{it}),
\qquad
\ell^T_{it}=\log\pi_T(y_{it}\mid h_{it}).
$$

原始分歧为

$$
d_{it}=\ell^T_{it}-\ell^R_{it}.
$$

论文认为 $d_{it}$ 同时包含题目相关的推理纠错和跨题目反复出现的风格差异。为此，它按 prompt 将 replay 划分为多个 fold，只用其他 fold 建立两类平滑 lookup table：一类按 token identity 聚合，另一类按归一化回答位置与参考策略 surprisal 分箱。二者平均形成可重复分歧的代理 $\widehat b_{it}$。

残差化 advantage 为

$$
A^{\mathrm{res}}_{it}(\theta)
=
\ell^T_{it}
-\widehat b_{it}
-\log\pi_\theta(y_{it}\mid h_{it}).
$$

2.0 因而不是更精确地估计原始 RKL，而是提出：跨教师原始分歧中含有不希望蒸馏的重复风格成分，应先修改有效教师 score。作者报告其在两个 cross-teacher 设置中相对 Lightning OPD 的平均数学成绩分别提升 3.1 和 1.0 个点，代码成绩均提升 1.4 个点。[^lightning-opd2]

这一结论需要保守理解。“跨 rollout 可预测分量”只是风格的操作性代理，并不保证所有可预测成分都是风格、所有残差都是正确推理。实验也集中于数学、代码和兼容的 Qwen-family tokenization。该工作是 2026 年 7 月预印本，仍需要跨模型家族和开放式生成复现。

### 3.4 第二条分支小结

| 方法 | 直接基线 | 解决的问题 | 修改的对象 |
| --- | --- | --- | --- |
| Standard online OPD | 学生轨迹上的 RKL | exposure bias | 每轮刷新当前学生前缀 |
| Lightning OPD | Online sampled OPD | 在线教师与重复 rollout 成本 | 用固定 $\pi_R$ replay 近似状态分布 |
| Lightning OPD 2.0 | Lightning OPD | cross-teacher 风格分歧污染 reward | 对缓存教师 score 做残差化 |

## 4. 教师 reward 是否始终可靠

第三条分支质疑一个更深的假设：即使 KL 估计器无偏、轨迹也是真正 on-policy，教师在每个学生前缀上的局部 log-prob 差是否都构成有用监督？答案并不总是肯定的。

### 4.1 Rethinking OPD：强教师不等于可蒸馏教师

Rethinking OPD 区分 sampled-token、Full-vocabulary 与条件 Top-k OPD，并发现训练是否成功不能只由教师 benchmark 分数解释。作者提出两个经验条件：师生应具有兼容的思维模式；教师还应提供学生训练中没有见过的新能力。[^rethink-opd]

成功训练通常伴随学生与教师高概率 token overlap 上升、熵差缩小。该工作报告，在其模型组合中，师生共享 Top-k token 承载约 97%--99% 的概率质量；只优化 overlap token 可接近完整 Top-k 效果。低 overlap 时，off-policy cold start 或 teacher-aligned prompt selection 可能比继续增大 $k$ 更重要。

这项工作改进的不是某个 KL 估计公式，而是**教师与初始化的选择诊断**：更强、更大的模型如果思维模式不兼容，仍可能提供学生难以利用的局部梯度。

### 4.2 TrOPD：处理高失配区域的极端 reward

当学生采样 token 在教师下概率极低时，

$$
r(a,s_t)=\log q(a\mid s_t)-\log p_\theta(a\mid s_t)
$$

会成为绝对值很大的负数，形成重尾梯度。TrOPD 根据师生解码一致性区分教师可可靠监督的 trust region 与 outlier region；在异常区域尝试 clipping、masking 或 Top-k forward KL，并加入教师前缀的 off-policy guidance。[^tropd]

它直接针对 sampled-token OPD 在**高 KL、高失配**区域的可靠性问题。代价是裁剪、屏蔽或替换散度会引入偏差，但可能比让错误极端梯度支配训练更可控。

### 4.3 KAT：低 KL 也可能没有监督价值

另一个失效模式恰好相反。学生一旦进入无可挽回的错误前缀，教师也只能在该语境下继续预测局部合理 token。此时师生可能表现为持续低 KL，但这种一致只是共同受困于错误状态，并不意味着轨迹质量高。

KAT 将其称为 KL agreement trap，并根据持续低 KL 动态终止后续 rollout。作者报告该方法减少了无效长后缀，并在数学基准上改善 avg@$k$ 与 pass@$k$。[^kat]

所以 KL 大小不是单调的监督质量指标：

- KL 很大，可能表示教师提供强纠错，也可能表示教师在学生状态上不可靠；
- KL 很小，可能表示师生已经对齐，也可能表示二者在错误前缀上共同失去纠错能力。

### 4.4 第三条分支小结

| 方法 | 直接基线 | 发现的问题 | 主要修改 |
| --- | --- | --- | --- |
| Rethinking OPD | 通用 OPD | 强教师、较大 $k$ 不保证有效 | 诊断思维模式、教师新增能力、overlap 与熵差 |
| TrOPD | Online sampled OPD | 高失配 token 产生不可靠极端 reward | trust region、clip/mask、异常区 FKL |
| KAT | Online sampled OPD | 错误前缀出现低 KL 弱监督 | 动态终止 agreement trap 后缀 |

## 5. 回到原问题：KL 应放在 Loss 还是 Advantage

现在可以在完整方法树中回答最初问题：

1. 若已经获得完整师生 logits，并希望精确计算固定前缀上的局部 RKL，直接 KL Loss 最简单。
2. 若只获得 sampled-token log-prob，则必须使用 stop-gradient reward 与 score-function / policy-gradient 计算图；它不是普通单 token supervised loss。
3. 若只获得 Top-k logits，必须说明支撑集来自谁、是否归一化、尾部质量如何处理。不能把未归一化 partial sum、条件 Top-k KL 与 Top-k baseline 混称为同一种目标。
4. Advantage 中的 KL 若只是 action-independent baseline，主要改变方差；若像 Lightning OPD 2.0 一样依赖 token identity，便是在修改 reward 和目标。
5. 即便 action 估计正确，还要继续检查轨迹是否 online、教师是否一致，以及当前前缀上的监督是否可靠。

对原知乎笔记的主要校正如下：

| 原主张 | 判断 | 更准确的表述 |
| --- | --- | --- |
| 全词表 KL-in-Loss 与 KL-in-Adv 等价 | 有条件成立 | 固定前缀、同一行为策略点、advantage detach、无裁剪时局部梯度相同 |
| sampled token 等同于 Top-1 | 不成立 | sampled token 按学生分布随机抽样；Top-1 是确定性 argmax |
| sampled-token KL-in-Loss 必然崩溃 | 不成立 | 固定前缀下，正确 PG estimator 的局部梯度无偏但高方差；普通单样本反传才会得到错误梯度 |
| 所有 Top-k KL-in-Loss 都把质量推向 tail | 过度概括 | 主要适用于某些未归一化局部目标；条件 Top-k 的主要问题是忽略支撑集外质量 |
| Rethinking OPD 靠负 KL clipping 才工作 | 来源对应有误 | 论文正文定义归一化子集 KL；不能把其他实现的 point-wise clipping 移作其成功原因 |





[^zhihu-note]: 琵琶流离，〈[OPD 实现细节拆解：KL 放在 Loss，还是放在 Advantage？](https://zhuanlan.zhihu.com/p/280565996)〉，知乎，编辑于 2026-08-05。本文依据用户保存的 PDF 导出版复核其公式与结论。
[^gkd]: Rishabh Agarwal et al., “[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649),” ICLR 2024. 论文提出 Generalized Knowledge Distillation，以学生自生成序列缓解训练与推理状态分布失配，并比较不同散度与学生/教师数据混合策略。
[^minillm]: Yuxian Gu et al., “[MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543),” ICLR 2024. 该工作以反向 KL 和策略梯度式优化蒸馏生成式语言模型，并讨论 exposure bias、长度归一化和方差缩减。
[^tml-opd]: Kevin Lu and Thinking Machines Lab, “[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/),” 2025. 文中公开 sampled-token reverse-KL reward 与 importance-sampling loss 的伪代码，并说明实验未采用 Top-k logit distillation。
[^rethink-opd]: Yaxuan Li et al., “[Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016),” arXiv:2604.13016, 2026. 该预印本区分 sampled-token、Full-vocabulary 与归一化 Top-k OPD，并分析 overlap、熵差、教师新增能力和长轨迹信号衰减。
[^kl-pitfalls]: Yunhao Tang and Remi Munos, “[On a Few Pitfalls in KL Divergence Gradient Estimation for RL](https://arxiv.org/abs/2506.09477),” arXiv:2506.09477, 2025. 作者分析对 KL 样本估计错误反传以及忽略序列结构所造成的梯度偏差。
[^vopd]: Minjae Oh et al., “[KL for a KL: On-Policy Distillation with Control Variate Baseline](https://arxiv.org/abs/2605.07865),” arXiv:2605.07865, 2026. 该预印本提出 vOPD，用闭式负反向 KL 作为 action-independent baseline，并区分 Top-k 主损失与 Top-k baseline 的偏差性质。
[^tropd]: Xingrun Xing et al., “[Trust Region On-Policy Distillation](https://arxiv.org/abs/2606.01249),” arXiv:2606.01249, 2026. 该预印本围绕师生分布失配下的监督可靠性，引入 trust region、outlier 处理与 off-policy guidance。
[^kat]: Haoran Xin et al., “[Escaping the KL Agreement Trap in On-Policy Distillation](https://arxiv.org/abs/2606.09471),” arXiv:2606.09471, 2026. 该预印本指出错误前缀上可能出现低 KL 但弱监督的 agreement trap，并提出在线终止规则。
[^lightning-opd]: Yecheng Wu, Song Han, and Han Cai, “[Lightning OPD: Efficient Post-Training for Large Reasoning Models with Offline On-Policy Distillation](https://arxiv.org/abs/2604.13010),” arXiv:2604.13010, 2026. 论文与[公开代码](https://github.com/jet-ai-projects/Lightning-OPD)提出固定 SFT reference rollout、离线缓存 chosen-token 教师 log-prob，并以 teacher consistency 解释离线与在线 OPD 的关系。
[^lightning-opd2]: Yecheng Wu, Song Han, and Han Cai, “[Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models](https://arxiv.org/abs/2607.28449),” arXiv:2607.28449, 2026. 该预印本以 rollout-level cross-fitting 估计跨样本重复出现的师生分歧，将其作为风格偏差代理从 token reward 中扣除。
[^entropy-opd]: Woogyeol Jin et al., “[Entropy-Aware On-Policy Distillation of Language Models](https://arxiv.org/abs/2603.07079),” arXiv:2603.07079, 2026. 该预印本在教师高熵 token 上引入 forward KL，以缓解纯反向 KL 的模式收缩和不稳定监督。
