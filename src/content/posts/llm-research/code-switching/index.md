---
title: "从语言混合到能力迁移：LLM Code-Switching 与低资源学习综述"
description: "系统梳理语码切换从社会语言现象、跨语言数据增强到 LLM 预训练、课程学习与混合语言推理的发展，并比较其改善低资源语言能力的机制、证据与边界。"
date: "2026-08-10"
category: "LLM 研究"
series: "跨语言推理与低资源学习"
status: "polished"
tags: ["Code-Switching", "语码切换", "低资源语言", "跨语言迁移", "多语言推理", "课程学习"]
source: "基于前期调研及 2021--2026 年原始论文复核"
featured: true
draft: false
---

## 摘要

语码切换（code-switching）原本描述多语者在同一话语中交替使用两种或多种语言的社会语言实践。在自然语言处理研究中，它先被视为一种偏离单语假设的困难输入，随后又被改造为跨语言迁移工具：研究者将高资源语言与低资源语言置于同一局部语境，通过词元替换、句子交替、混合推理轨迹或渐进式课程，为模型建立可学习的跨语言连接。

本文追踪这条从“待处理现象”到“训练机制”的研究主线，并集中回答三个问题：第一，LLM 中的语码切换究竟包括哪些不同现象；第二，哪些工作真正利用语码切换改善了低资源语言的理解、知识调用、领域适配或推理；第三，这些增益来自何种机制，在哪些条件下会失效。现有证据支持一个有条件的结论：**有效的并不是任意语言混合，而是保持语义、结构与任务目标的受控共现，以及从高资源支架逐步过渡到目标语言能力的训练路径。** 过量替换、错误的矩阵语言、非自然切换点和缺失的输出语言约束，都可能抵消收益。

## 综述范围与证据口径

本文是一篇问题导向的叙述性综述，不声称完成严格的系统综述或元分析。前期笔记用于建立种子文献，补充检索则以 ACL Anthology、原始论文和作者公开预印本为主，覆盖截至 **2026 年 8 月 10 日**可核验的文本研究。2026 年 ACL 的领域综述统计了 327 项研究、15 类以上任务、30 多个数据集和 80 多种语言，说明 code-switching 已经从少数语言对的序列标注问题扩展到生成、检索、推理和对齐；本文不重复其全任务目录，而专注于**低资源迁移与推理能力形成**。[^cs-llm-survey]

“低资源”在本文中是相对概念，至少包括三种情形：目标语言预训练文本少；高质量任务或领域监督少；模型虽见过该语言，但在推理、对齐或专业知识上远弱于英语。韩语在全球网络语料中并非典型极低资源语言，但在英语中心模型的长推理监督或特定领域中仍可能构成相对低资源条件。本文会保留原论文的语言分层，同时避免把所有非英语语言统称为低资源语言。

证据强度也需要区分：论文在受控语料上观察到准确率提升，是**结果证据**；移除 code-switching 数据后性能和表征对齐同时下降，是较强的**消融证据**；隐藏状态更接近跨语言平行句，只能作为**机制线索**，还不足以证明模型内部存在单一的“语言开关”。

## 1. 先把概念分开：同一个词指向四类问题

### 1.1 社会语言学意义上的语码切换

语码切换不是把两种语言随机搅在一起。多语者可能为了引用原话、保留术语、表达身份、强调信息、适配交谈对象或填补词汇空缺而切换语言；切换位置还受到语法、语篇和社群规范约束。Doğruöz 等人的综述提醒计算研究：只做词级 language ID，无法覆盖语码切换的结构和社会功能。[^cs-survey]

从结构上，常见分类包括：

1. **句间切换**：语言在句子或话轮边界处变化。
2. **句内切换**：另一语言的词或短语嵌入当前句子。
3. **词内切换**：词根与词缀来自不同语言或语言变体。

句内切换还可用 Matrix Language Frame（MLF）描述：矩阵语言提供主要形态句法框架，嵌入语言贡献内容词或局部短语。这个方向性非常重要，因为“在英语句法中嵌入韩语实体”和“在韩语句法中嵌入英语术语”不是同一种输入分布。EnKoQA 正是按 MLF 构造英韩问题，并发现保留韩语文化实体有时比完全英语化更容易调用韩国特有知识。[^knowledge-switch]

### 1.2 LLM 研究中的四种对象

当前文献把至少四类行为都叫作 code-switching 或 language mixing：

| 对象 | 谁在切换 | 研究问题 | 成功标准 |
|---|---|---|---|
| 自然混语输入 | 用户或真实语料 | 模型能否理解真实多语表达 | 任务正确性、自然度、鲁棒性 |
| 合成混语数据 | 数据构造器 | 是否能改善跨语言表示和数据效率 | 目标语言增益、原能力保持、token 效率 |
| 混合语言推理 | 模型或训练器 | 是否能借用高资源推理支架并保留目标语义 | 推理正确性、锚点保持、语言成本 |
| 非预期语言侵入 | 模型失控 | 为何回答语言错误或生成中途换语 | 输出语言一致性、指令遵循 |

这四类对象不能互相替代。一个模型能够接受中文夹英文的输入，不表示它会自然地生成混语；一个训练课程包含混语，也不表示部署时应继续输出混语；推理轨迹中出现英语，既可能是有益支架，也可能是目标语言控制失败。EMNLP 2023 的系统评测已经表明，多语言 LLM 在情感分析、翻译、摘要和词级语言识别上仍可能落后于更小的任务微调模型，因此“多语言模型”不天然等于“合格的 code-switcher”。[^not-yet-cs]

## 2. 研究脉络：从鲁棒性问题到可设计的迁移路径

该方向的发展不是从 LLM 才开始，而是经历了四次问题重构。

| 阶段 | 主问题 | 代表方法 | 方法局限 |
|---|---|---|---|
| 语码识别与专门任务 | 如何处理真实混语文本 | language ID、POS、NER、ASR、MT | 数据集小，语言对和社群覆盖有限 |
| 跨语言数据增强 | 能否用混语连接源语言监督与目标语言 | 随机词替换、上下文替换、自训练 | 合成句可能不合语法，常只验证分类/标注 |
| LLM 预训练与适配 | 混语能否提升表示对齐和低资源数据效率 | SynCS、CSCL、MIGRATE | 机制与数据质量耦合，训练成本仍高 |
| 推理与对齐 | 何时、以何种粒度切换推理语言 | CSICL、Language-Mixed CoT、PCS、CURE-Med | 英语中心化、轨迹真实性和输出控制仍未解决 |

2021 年的 Multilingual Code-Switching 将源语言样本中的词随机翻译到多种目标语言，用于 mBERT 的零样本意图识别和槽位填充；在 MultiATIS++ 的八种语言上，作者报告平均意图准确率提高 4.2 个百分点、槽位 F1 提高 1.8 个百分点。[^random-cs] 这类工作确立了一个基础思路：不必把整条监督样本翻译成目标语言，只要让同一任务结构中出现目标语言片段，就可能改善跨语言泛化。

随后研究开始纠正“随机替换”的粗糙假设。Toward the Limitation of Code-Switching 根据上下文相似度选择替换词，减少不合语法样本，在 30 多种语言的 POS/NER 上优于原始 code-switching 方法。[^context-cs] 2024 年的 Progressive Code-Switching 又把替换难度显式化：先按词相关性估计替换影响，通过温度生成由易到难的样本，再由调度器决定何时提高难度。[^pcs-2024] 同年，马耳他语研究依据词源只处理阿拉伯语来源词，优于对全部词进行无差别转写或翻译。[^maltese] 这些工作共同完成了一次观念转变：**切换策略本身是需要建模的变量，而不是无关紧要的数据扰动。**

## 3. 一个统一分析框架：桥梁、课程与路由

设高资源语言为 $H$，目标语言为 $L$，原始语义内容为 $z$。数据构造器 $C$ 根据切换策略 $m$ 生成混合序列：

$$
x_{\mathrm{mix}} = C(x_H, x_L; m).
$$

策略 $m$ 至少包含五个维度：矩阵语言、切换粒度、替换或注释操作、切换密度、以及切换位置。不同研究可被统一放入三层框架。

### 3.1 共现桥梁：在同一条件上下文中连接表示

单语语料只分别优化 $P(x_H)$ 与 $P(x_L)$。平行语料给出整句对应，但模型仍可能把两种语言当作两个相邻段落来处理。局部替换则把目标语言 token 放入高资源语言已经熟悉的条件上下文：

$$
\mathcal{L}_{\mathrm{CS}}
=
-\sum_t \log p_\theta
\left(x^{\mathrm{mix}}_t \mid x^{\mathrm{mix}}_{<t}\right).
$$

当英语语境中的“risk premium”被替换为目标语言对应词，模型必须利用同一主题、句法和邻近概念预测该词及其后续内容。它因此获得比两个孤立单语文档更直接的跨语言条件共现。这是 code-switching 可能改善词汇和表示对齐的核心解释。

但“共现”不等于“等价”。错误翻译、破坏语法的替换或无关语言片段同样会被模型学习。因此，语义保持、结构约束和数据过滤不是附属清洗，而是方法的一部分。

### 3.2 课程：控制跨语言迁移的优化距离

若直接要求英语中心模型完全用目标语言建模或推理，优化目标会同时改变词汇、句法、知识表达和推理形式。课程方法把这个大跳跃拆成中间分布：

$$
q_0(x_H)
\rightarrow q_1(x_{H/L}^{\mathrm{token}})
\rightarrow q_2(x_{H/L}^{\mathrm{sent}})
\rightarrow q_3(x_L).
$$

这里的价值并非“像人类学语言”这一比喻本身，而是每一阶段只改变部分条件分布，让参数在保留原能力的同时逐步适应目标语言。CSCL 的消融显示，使用同一批 token 级、句级和单语数据时，按课程顺序训练优于随机混合，说明数据成分与训练次序都有贡献。[^cscl]

### 3.3 路由：为两种语言分配不同功能

推理场景中的 code-switching 不只负责表示对齐，还负责能力路由。高资源语言可以承载形式化推理模板，目标语言保留实体、文化概念、专业术语和最终表达。把推理轨迹记为 $r=(r_1,\ldots,r_T)$，语言策略可写为：

$$
\ell_t
=
\pi_{\mathrm{lang}}
\left(x, r_{<t}, \text{task}, \text{user constraint}\right),
\qquad
\ell_t \in \{H,L\}.
$$

真正的问题不是“是否混语”，而是策略 $\pi_{\mathrm{lang}}$ 是否在正确的位置调用正确语言，并最终服从用户要求。Language-Mixed CoT 把英语作为 reasoning anchor、韩语作为 semantic anchor；CURE-Med 则在训练奖励中把逻辑正确性与语言一致性分开。[^mixed-cot] [^curemed]

## 4. 低资源场景中的主要算法路线

### 4.1 SynCS：把自然偶然共现改造成可扩展预训练信号

Wang 等人首先分析 FineWeb-Edu 与 Chinese-FineWeb-Edu-v2 中的英中混语，将其分成四类：句级/词级与注释/替换的笛卡尔组合。注释保留原文并附上另一语言，替换则让另一语言片段直接承担原位置的语义。[^syncs]

论文随后在 60B 英语 token 与 600M 中文 token 的 100:1 失衡条件下，从头训练 1.5B 模型。移除自然 code-switching 后，中文基准平均分约下降 5 点，平行句表示对齐指标 MEXA 从 0.66 降至 0.43。作者据此提出 SynCS：句级样本由 TowerInstruct 翻译并替换/注释；词级样本先由 GPT-4o-mini 从平行语料生成，再蒸馏到 Qwen2.5-3B-Instruct，使其能从单语文本低成本合成混语。[^syncs]

这项工作的低资源价值体现在**单位目标语言 token 的效率**。在该受控英中设置中，100M 个英语矩阵的词级替换 token 得到 43.1 的中文平均分，与增加 2,000M 单语中文 token 的 43.0 相当，因此作者称其达到约 20 倍数据效率。这个数字不能直接外推到任意语言或真实生产模型；它依赖模拟的数据比例、特定任务与目标 token 计数。但其消融至少说明：在固定实验中，**目标词进入高资源上下文的位置**可能比单纯增加目标语料更有信息密度。[^syncs]

SynCS 还揭示三项边界：

1. 替换通常比注释更有效，因为目标 token 必须承担预测功能，而不是作为可忽略的括号附注。
2. 修改超过约 60% 的低资源文档后性能下降，说明目标语言单语结构不可被无限侵蚀。
3. 结果随矩阵语言和粒度变化；“更多混语”不是单调增益。

### 4.2 CSCL：从词级桥梁逐步撤去高资源支架

Code-Switching Curriculum Learning（CSCL）把持续预训练拆为三个连续阶段：

1. **token-level CS**：在平行语料的基础上生成词级混语句，显式建立局部词义连接；
2. **sentence-level CS**：同一语义语境中交替使用目标语言句子与英语句子，但不是把同一句重复翻译两次；
3. **monolingual target + English**：撤去混语支架，完成目标语言建模并维持英语能力。

主实验使用 Qwen2，扩展实验还覆盖 Gemma 2 与 Phi 3.5。相较于只使用韩语和英语单语语料的持续预训练，CSCL 在 K-MMLU 和 CLIcK 上分别提高 4.3 与 9.5 个百分点。对 Qwen2 1.5B 的跨语言扩展中，印尼语 MMMLU 从单语方案的 40.5 提升到 52.4；同一表中的日语由 54.3 提升到 55.9，韩语由 49.4 提升到 51.2。[^cscl]

更重要的是，训练包含 code-switching，并未导致模型必须在部署时混语。论文在韩语摘要和机器翻译中观察到目标语言生成质量提高，非预期 code-switching 比例没有显著增加。这说明混语可以是**训练期脚手架**，而非产品输出格式。CSCL 还降低了部分韩语及混语越狱输入的攻击成功率，但该安全结论来自有限基准与自动评委，不能扩展为普遍安全保证。[^cscl]

### 4.3 MIGRATE：用少量混语迁移领域词汇，而非重训全部知识

通用语言迁移与领域专家迁移是两类问题。一个英语科学模型即便能理解普通越南语，也可能没有建立“经验分层”“唯一性”等专业词与内部领域表示的对应。MIGRATE 针对的正是这个词汇入口瓶颈。[^migrate]

其算法分为四步：

1. 对英语领域语料做 POS 标注，抽取承载专业语义的名词；
2. 用 NLLB-200-distilled-1.3B 将名词翻译到阿拉伯语、孟加拉语、德语、西班牙语或越南语，并替换原名词，构造最多 3M token 的混语语料；
3. 在混语语料上继续训练目标语言 fastText 静态词向量；
4. 将跨语言静态空间用于初始化目标 tokenizer 的新 embedding，再执行语言适配预训练（LAPT）。

作者将 Galactica-1.3B 科学模型与 Rho-Math-7B-v0.1 数学模型迁移到五种语言。数学 MMLU 上，FOCUS 的平均准确率为 0.2359，MIGRATE-1M 为 0.2440；3M 版本反而为 0.2392，说明更多混语并不保证更好。去除 code-switching 后，1M 版本从 0.2440 降到 0.2415，支持“混语改进词汇对齐”的较窄结论。[^migrate]

MIGRATE 的贡献不是证明句法或长推理已经跨语言共享，而是展示一种资源节约的模块化方案：当瓶颈集中在领域词汇和 tokenizer 入口时，少量经过词性筛选的混语可比大规模目标领域语料更容易获得。它同时依赖目标语言分词器、机器翻译、POS 工具和静态词向量质量，因此对工具同样稀缺的语言未必直接适用。

### 4.4 Knowledge Switch：保留不可翻译的文化与本地知识锚点

低资源问题有时并非模型完全没有知识，而是翻译后的查询没有激活正确记忆。EnKoQA 从韩国文化与语言基准中构造 2,372 道英韩混语选择题：以英语为矩阵语言，将韩语内容词按 MLF 规则嵌入；每题生成多个 30%--90% 混合比例候选，再由人工选择自然且忠实的版本。[^knowledge-switch]

在 GPT-4o、Claude 3.5、Solar、Llama 3 与 Gemma 2 等模型上，混语问题总体常优于全英语与回译韩语，优势在历史、传统等语言敏感领域更明显。以 GPT-4o 为例，总准确率为 78.23，英语为 73.33，回译韩语为 71.49；但在一般知识、政治与法律中效果较不一致。[^knowledge-switch]

这项工作把机制拆成“知识识别”与“知识利用”，比单看最终答案更接近真实问题：韩语实体可能帮助模型检索韩国知识，英语框架则维持指令和推理稳定。不过，它主要是英韩合成基准上的推理时干预，不能证明模型存在离散神经模块意义上的 knowledge switch，也不能替代真实社区混语评测。

### 4.5 CSICL：不更新参数的渐进式上下文桥梁

Code-Switching In-Context Learning（CSICL）是一种纯提示方法。它使用五个示例，在 demonstrations 与指令中由目标语言逐步过渡到英语，使模型显式经过一条目标语言到高资源推理空间的路径。论文在 4 个 LLM、6 个数据集和 10 种语言上，相对跨语言 ICL 报告目标语言平均提高 3.1 个百分点、未见语言提高 1.9 个百分点；低资源组的对应增益为 14.7 与 5.3。[^csicl]

CSICL 的优点是无需训练，可快速验证某模型是否受益于语言桥梁；缺点也很直接：它调用的是模型已经拥有的英语中心能力，不能修复 tokenizer、目标语言知识或输出对齐的参数缺口。其“未见语言”结果说明提示结构可能迁移，但不应解释为新语言已被模型学会。

### 4.6 从混合 CoT 到目标语言推理：轨迹级课程

推理模型将切换单位从 token 或句子推进到**推理步骤**。Language-Mixed CoT 在韩语案例中，让英语承担主要逻辑展开，让韩语保留实体、引用、术语和文化语义。YI-SANG 数据包含 5.79M 韩语提示、3.7M 条由 Qwen3-32B 生成的长推理轨迹，并筛出 260K 高收益样本训练 4B--35B 的多个模型家族；作者报告混合轨迹优于全英语或全韩语 CoT，中小模型在九项评测上的平均提升尤其明显。[^mixed-cot]

Think Multilingual, Not Harder 则先从多模型、多语言、多任务轨迹中识别自然出现且与成功相关的切换行为，再比较机器翻译、随机混合、母语推理和行为筛选后的 code-switching 微调。其结论不是“混语越多越好”，而是语义正确、密度适中、功能明确的切换可能有益；过高的混合频率和整合密度会伤害推理。该文还发现，仅进行翻译微调也会间接改变推理中的语言切换，说明推理语言策略与一般跨语言训练并非完全独立。[^think-multilingual]

2026 年的另一项 Progressive Code-Switching（与 2024 年同名缩写 PCS 不是同一方法）进一步把目标设为**最终完全使用目标语言推理**。它先将模型原有英语推理轨迹的一部分步骤翻译为目标语言，用 SFT 初始化混语能力；随后通过强化学习的步骤级语言一致性课程，逐渐提高目标语言步骤占比，直到移除英语支架。该方案不依赖更强教师或在线 LLM judge，核心是利用模型自己的英语轨迹和轻量翻译建立平滑迁移路径。五种语言上的预印本实验显示，它能在维持准确率的同时缩小英语与目标语言推理差距，但结论仍需在更多模型与真实低资源语言上复核。[^pcs-2026]

医疗场景的 CURE-Med 使用类似思想，但把课程建立在语言资源等级和可验证奖励上。它先对 Qwen2.5-Instruct 系列做 code-switch-aware SFT，再用 GRPO 按高资源到中/低资源语言推进，同时奖励逻辑正确性、语言一致性和格式。32B 模型中，普通多语言 SFT 的逻辑正确率为 49.69%，混语 SFT 提高到 66.34%，完整课程 GRPO 达到 70.04%；这表明主要跃升来自结构化监督，RL 是后续增量。[^curemed] 医疗结果仍是研究基准证据，不代表临床安全或可直接部署。

## 5. 方法对照：它们究竟改了什么

| 方法 | 阶段 | 矩阵/过渡方向 | 切换粒度 | 基础或学生模型 | 训练/辅助数据 | 低资源收益证据 | 主要边界 |
|---|---|---|---|---|---|---|---|
| Multilingual CS[^random-cs] | 下游微调 | 英语监督中插入多语言 | token | mBERT 类模型 | MultiATIS++、随机翻译词 | 8 语种 intent +4.2pp，slot F1 +1.8 | 任务较窄，语言自然度有限 |
| Context-aware CS[^context-cs] | 下游微调 | 源语到目标语 | token | mBERT | 词典与上下文相似度 | 30+ 语种 POS/NER 优于随机替换 | 依赖词典，难覆盖生成任务 |
| PCS 2024[^pcs-2024] | 下游微调 | 从低难度替换到高难度 | token | 多语言预训练编码器 | 相关性难度、温度与调度器 | 10 语种三类零样本任务提升 | 不是生成式推理课程 |
| SynCS[^syncs] | 从头/继续预训练 | 高资源矩阵嵌入目标语为主 | token、sentence | 1.5B、7B 自回归 LM | 60B 英语 + 600M 中文等；合成混语 | 受控设置下 100M 目标 token 约等效 2B 单语 token | 20 倍仅为特定实验；高密度会退化 |
| CSCL[^cscl] | 持续预训练 | token CS → sentence CS → 目标语 | token、sentence | Qwen2/2.5、Gemma2、Phi3.5 | 合成 token CS、平行语境、单语语料 | 印尼语 MMMLU 40.5 → 52.4；减轻遗忘 | 需要多阶段训练和较大语料 |
| MIGRATE[^migrate] | 词表/领域适配 | 英语领域句中替换目标语名词 | domain token | Galactica-1.3B、Rho-Math-7B | scientific_papers、OpenWebMath、NLLB、fastText | 1M 混语改善五语领域评测 | 主要迁移词汇入口；3M 不总优于 1M |
| CSICL[^csicl] | 推理时提示 | 目标语示例渐进到英语 | sentence、demo | 4 个闭源/开放 LLM | 5-shot demonstrations | 低资源目标组平均 +14.7 | 不更新参数，依赖既有英语能力 |
| Language-Mixed CoT[^mixed-cot] | SFT/轨迹蒸馏 | 英语推理 + 目标语语义锚点 | span、reasoning step | 4B--35B 六类模型 | YI-SANG 轨迹与 260K 筛选集 | 韩语推理与文化任务显著提升 | 以英韩为主，教师轨迹质量关键 |
| PCS 2026[^pcs-2026] | SFT + RL | 英语步骤逐步替换为目标语 | reasoning step | 英语强推理模型 | 自身英语轨迹 + 轻量翻译 | 五语上缩小目标语/英语差距 | 预印本，细粒度复现证据仍少 |
| CURE-Med[^curemed] | SFT + 课程 RL | 高到低资源，混语到语言一致 | reasoning step | Qwen2.5 1.5B--32B | 13 语种医疗题与可验证奖励 | 32B 逻辑 49.69 → 66.34 → 70.04 | 医疗自动评测不等于临床安全 |

这张表同时说明：code-switching 不是一个可以直接比较的单一算法。SynCS 改变预训练数据分布，MIGRATE 改变 embedding 初始化，CSICL 改变上下文，PCS 2026 改变推理轨迹和 RL 课程。若把它们全部归结为“加入双语文本”，就会丢失真正可复现的设计变量。

## 6. 为什么可能有效：六种机制与对应证据

### 6.1 局部语义对齐

目标 token 与高资源上下文共同出现，使二者共享预测条件。SynCS 移除自然混语后 MEXA 下降，以及加入合成替换后多层表征对齐提高，是这一机制的直接线索。[^syncs] 但 2026 年对预训练混合文档的受控研究给出重要限定：平行数据几乎恢复了被移除的翻译能力，而 code-switching 对翻译贡献很小；跨语言问答和一般推理在移除双语文档后又基本稳定。[^mixed-docs] 因此，code-switching 不是所有跨语言能力的唯一来源，不同任务依赖不同类型的双语信号。

### 6.2 高资源句法与目标词汇的组合复用

英语矩阵保留模型熟悉的句法和任务模板，目标语言片段提供词汇暴露。这解释了 SynCS 中高资源矩阵的替换扩展性，也解释了 CSICL 为何能在不训练时提供增益。但它同时可能固化英语中心：目标语言被限制为局部词汇，而不是完整表达与推理媒介。

### 6.3 更短的优化路径与更少的灾难性遗忘

CSCL 与 PCS 2026 不要求模型一步切换到全目标语言，而是让语言分布逐渐变化。CSCL 在相同数据量下优于随机顺序，并更好保留英语任务，支持课程可降低训练冲击的解释。[^cscl] 这仍不是一般定理；课程顺序应由任务、模型既有语言能力和最终输出目标共同确定。

### 6.4 领域术语与文化实体作为检索锚点

MIGRATE 的名词替换、EnKoQA 的韩语文化短语、Language-Mixed CoT 的目标语实体，都在利用词面锚点连接输入与模型记忆。[^migrate] [^knowledge-switch] [^mixed-cot] 这种机制尤其适合专名、药物、法律制度和地方文化，因为完全翻译可能改变指称或丢失训练时见过的原名。

### 6.5 高资源推理模板与目标语义的功能分工

长推理中，语言可以承担不同角色。模型在形式化步骤上使用训练充分的语言，在引用题面、保留单位、实体或结论时回到目标语言。语言混合研究覆盖 15 种语言、7 个难度等级和 18 个学科，发现任务难度和 STEM 程度与混语模式相关，且输出脚本偏好与内部表示脚本偏好接近。[^langmix] 这说明混语并非总是最后一层的格式错误，但“相关”仍不等于该语言切换造成了正确答案。

### 6.6 语言路由与输出对齐的显式监督

若训练只奖励答案正确，模型可能用错误语言给出正确答案。CURE-Med 将逻辑与语言奖励分开；OLA 则发现前沿模型面对混语提示时经常误判用户期望的回答语言，而约 1,000 个偏好对的 code-switch-aware DPO 已能显著减少错配。[^curemed] [^ola] 这说明输出语言控制主要是对齐目标，不能指望更长 CoT 自动解决。

## 7. 反例与失效条件：code-switching 不是免费增益

### 7.1 方向不对称

Lost in the Mix 在 Belebele、MMLU 与 XNLI 的五种语言上构造受控混语版本：把非英语 token 插入英语语境通常降低准确率，而把英语嵌入非英语语境有时改善表现；ICL 效果不稳定，微调的改善更可靠但幅度有限。[^lost-mix] CoVoSwitch 也发现，多语言翻译模型更擅长把混语翻成英语；低资源语言翻入英语受益较多，反向生成低资源语言时甚至可能不如保留原始混语输入。[^covoswitch]

这种不对称说明当前收益往往来自高资源路径，而不是两种语言已真正对等。研究报告必须写清 $H\rightarrow L$ 与 $L\rightarrow H$，不能只给语言平均分。

### 7.2 切换密度存在最优区间

SynCS 修改过多低资源句子后性能下降；Think Multilingual 也观察到过密、过频的切换与较差推理相关。[^syncs] [^think-multilingual] 原因可能包括矩阵语言结构被破坏、目标语言连续建模信号减少、tokenizer 碎片化，以及模型将注意力消耗在语言识别而非任务上。

### 7.3 合成自然度与语法合法性

随机词典替换会制造现实中不可能出现的屈折、词序与功能词组合。上下文替换和 MLF 约束能缓解问题，却依赖词典、分析器或生成模型，而这些工具本身在真正低资源语言中往往最弱。[^context-cs] [^knowledge-switch] 用强 LLM 合成数据还可能把它的语言偏好、文化误译和模板痕迹蒸馏进学生。

### 7.4 任务收益不可互推

低 perplexity、跨语言表示更近、翻译更好、知识问答更准和目标语言推理更强是不同结论。2026 年混合文档消融显示平行语料主要支撑翻译，而一般跨语言推理对双语文档移除并不敏感；MIGRATE 的提升主要指向领域词汇入口；EnKoQA 的优势集中在文化敏感题。[^mixed-docs] [^migrate] [^knowledge-switch] 因而，不能由一个指标推断完整语言能力。

### 7.5 英语支架可能变成英语依赖

CSICL 和 Language-Mixed CoT 在现实训练分布下有效，但它们也可能强化“真正推理由英语完成”的制度安排。对数学形式化任务，这可能是可接受的工程折中；对地方知识、法律、医疗或文化表达，英语改写可能改变问题本身。更长期的目标应是让推理语言成为可选择的路由变量，而不是永久默认英语。

## 8. 如何严谨评估低资源收益

一项可信实验至少应同时回答“是否更准”“为何更准”和“付出了什么代价”。推荐将评测拆为六层：

1. **输入可达性**：token 膨胀率、切词碎片、语言识别与混语理解。
2. **任务能力**：按语言、领域、难度分别报告准确率、F1、pass@k 或生成质量。
3. **语言行为**：Code-Mixing Index、切换点自然度、目标语言占比、非预期 intrusion rate。
4. **语义保持**：被替换 span 的翻译一致性、实体/单位/否定词保留、人工忠实度。
5. **迁移代价**：高资源语言能力保持、灾难性遗忘、训练 token 与算力、推理时延。
6. **公平与安全**：最差语言组、未见语言/脚本、越狱与拒答、母语者和领域专家复核。

基线必须在相同 token 或算力预算下比较：目标语言单语持续预训练、高低资源单语混合、整句平行数据、随机 code-switching、结构约束 code-switching、translate-test 与直接 prompting。只有这样，才能判断增益来自“语言混合的结构”，还是简单地多看了目标语言 token。

建议采用如下消融矩阵：

| 变量 | 最低消融设置 | 要回答的问题 |
|---|---|---|
| 矩阵语言 | $H$ matrix vs. $L$ matrix | 收益是否依赖英语/高资源句法 |
| 粒度 | token vs. span vs. sentence vs. reasoning step | 哪一层提供有效连接 |
| 操作 | annotation vs. replacement | 重复翻译与条件替换谁更有效 |
| 密度 | 低、中、高，且固定新增目标 token | 是否存在过量混合拐点 |
| 选择策略 | 随机、上下文、句法、任务相关、学习式 | 结构信息是否真的必要 |
| 课程 | 随机混合 vs. 固定顺序 vs. 自适应顺序 | 增益来自数据还是优化路径 |
| 输出约束 | 无约束、显式语言 reward、偏好对齐 | 正确性与语言一致性是否冲突 |

OOD 评测尤其重要。训练未见语言可以检验切换策略是否学习到一般桥梁；训练未见脚本检验是否只是共享字符捷径；训练未见领域检验知识迁移；真实社区混语检验合成句的生态有效性。四者应分别标注，不能统称为“泛化”。

## 9. 面向新低资源语言的可实施研究方案

若要将现有证据变成一个可复现项目，可以采用以下路线。

### 9.1 先定位瓶颈

分别测试目标语言的 tokenization、单语理解、翻译、领域词汇、推理和输出语言一致性。若主要问题是新词 embedding，优先考虑 MIGRATE 类词汇迁移；若基础语言尚可但推理差，考虑混合 CoT 或步骤级课程；若只有推理时资源，先用 CSICL 验证桥梁假设。

### 9.2 构建三类互补数据

1. **自然混语小样本**：由母语者标注矩阵语言、切换点、语用功能，作为真实性评测集，而非直接追求规模。
2. **受控合成训练集**：从可靠平行或单语语料生成 token/span/sentence 三种粒度，保留实体、否定、数字和术语约束。
3. **目标语言连续文本**：保证模型仍学习完整句法和长程语篇，防止所有目标语言都沦为嵌入片段。

### 9.3 训练采用“桥梁建立—支架撤离—输出对齐”

第一阶段用低密度、结构可靠的局部替换建立词义桥梁；第二阶段增加句子或推理步骤级切换；第三阶段提高目标语言连续段落与目标语言推理比例；最后加入输出语言偏好或语言一致性奖励。若目标是服务真实混语用户，还应保留单独的混语理解和自然生成能力，而不是只优化单语终点。

### 9.4 数据治理不能后置

低资源语言并不等于可无条件抓取的资源。社区成员应参与语料许可、方言与脚本选择、文化实体翻译、冒犯性内容判断和评测解释。合成数据只能放大已有映射，无法替代母语者决定何种切换自然、何种概念不应被英语化。

## 10. 尚未解决的研究问题

1. **真正的因果机制是什么？** 现有表征探针与消融支持局部对齐解释，但还不清楚增益来自共享语义、token 共现、正则化，还是模型对高资源上下文的捷径利用。
2. **如何学习切换策略？** 多数方法仍用随机、词性或固定比例。更合理的策略应根据语义风险、模型不确定性、任务阶段和用户偏好决定何时切换。
3. **高资源支架何时可以撤去？** 课程终点可能是全目标语言、可控混语，或只在隐式推理中借用高资源语言。三种产品目标需要不同训练和评测。
4. **如何跨脚本和跨形态迁移？** 对黏着语、丰富屈折语言与非拉丁脚本，词级替换更容易破坏边界；词素、短语和转写的联合策略仍缺少大规模比较。
5. **如何避免英语中心化被重新包装为公平？** 如果低资源提升只发生在英语矩阵输入或翻英输出，系统仍把英语设为能力入口。研究需要同时报告目标语言作为矩阵、推理和最终输出时的结果。
6. **真实用户是否从中受益？** 许多基准是机器生成混语。下一阶段需要社区语料、对话语用、母语者偏好和长期交互评测，而非只在翻译基准上验证。

## 11. 结论

LLM 中的 code-switching 研究已经形成一条清晰但并非线性的主线：早期工作把混语当作需要识别和鲁棒处理的特殊输入；跨语言迁移研究把它改造成词级数据增强；LLM 预训练进一步把它用于提高目标 token 的信息密度和跨语言表示对齐；推理模型则把切换推进到语义锚点、推理步骤和语言课程。

这些工作最稳健的共同点不是“混合两种语言”，而是三个更具体的设计原则：**在同一语义条件下建立跨语言共现，用课程控制从高资源能力到目标语言能力的优化距离，并把推理语言、术语锚点和最终输出语言作为可独立监督的路由变量。** SynCS、CSCL、MIGRATE、CSICL、Language-Mixed CoT 与 PCS 分别干预不同层次，不应被视为同一种算法的替代版本。

现有结果同样留下清楚的警戒线：方向不对称、过量混合、合成不自然、任务指标互不等价，以及英语支架固化。因而，code-switching 不是低资源学习的通用解，而是一类可设计的中间表示与训练路径。它的研究价值，正在于让我们能够精确追问：模型缺失的是词汇入口、语义对齐、领域知识、推理策略，还是对用户语言意图的尊重。

## 参考注脚

[^cs-survey]: A. Seza Doğruöz et al., “[A Survey of Code-switching: Linguistic and Social Perspectives for Language Technologies](https://aclanthology.org/2021.acl-long.131/),” ACL-IJCNLP, 2021。
[^cs-llm-survey]: Rajvee Sheth et al., “[Beyond Monolingual Assumptions: A Survey on Code-Switched NLP in the Era of Large Language Models across Modalities](https://aclanthology.org/2026.acl-long.386/),” ACL, 2026。
[^not-yet-cs]: Ruochen Zhang et al., “[Multilingual Large Language Models Are Not (Yet) Code-Switchers](https://aclanthology.org/2023.emnlp-main.774/),” EMNLP, 2023。
[^random-cs]: Jitin Krishnan et al., “[Multilingual Code-Switching for Zero-Shot Cross-Lingual Intent Prediction and Slot Filling](https://aclanthology.org/2021.mrl-1.18/),” MRL, 2021。
[^context-cs]: Yukun Feng, Feng Li, and Philipp Koehn, “[Toward the Limitation of Code-Switching in Cross-Lingual Transfer](https://aclanthology.org/2022.emnlp-main.400/),” EMNLP, 2022。
[^pcs-2024]: Zhuoran Li et al., “[Improving Zero-Shot Cross-Lingual Transfer via Progressive Code-Switching](https://arxiv.org/abs/2406.13361),” arXiv:2406.13361, 2024。该文研究词级数据增强，不应与 2026 年同名的推理迁移方法混淆。
[^maltese]: Kurt Micallef et al., “[Cross-Lingual Transfer from Related Languages: Treating Low-Resource Maltese as Multilingual Code-Switching](https://aclanthology.org/2024.eacl-long.61/),” EACL, 2024。
[^covoswitch]: Yeeun Kang, “[CoVoSwitch: Machine Translation of Synthetic Code-Switched Text Based on Intonation Units](https://aclanthology.org/2024.acl-srw.40/),” ACL SRW, 2024。
[^syncs]: Zhijun Wang et al., “[Investigating and Scaling up Code-Switching for Multilingual Language Model Pre-Training](https://aclanthology.org/2025.findings-acl.575/),” Findings of ACL, 2025。
[^cscl]: Haneul Yoo et al., “[Code-Switching Curriculum Learning for Multilingual Transfer in LLMs](https://aclanthology.org/2025.findings-acl.407/),” Findings of ACL, 2025。
[^migrate]: Seongtae Hong et al., “[MIGRATE: Cross-Lingual Adaptation of Domain-Specific LLMs through Code-Switching and Embedding Transfer](https://aclanthology.org/2025.coling-main.617/),” COLING, 2025。
[^knowledge-switch]: Seoyeon Kim et al., “[Can Code-Switched Texts Activate a Knowledge Switch in LLMs? A Case Study on English-Korean Code-Switching](https://aclanthology.org/2025.findings-emnlp.1215/),” Findings of EMNLP, 2025。
[^csicl]: Haneul Yoo et al., “[Code-Switching In-Context Learning for Cross-Lingual Transfer of Large Language Models](https://arxiv.org/abs/2510.05678),” arXiv:2510.05678, 2025。
[^mixed-cot]: Guijin Son et al., “[Pushing on Multilingual Reasoning Models with Language-Mixed Chain-of-Thought](https://arxiv.org/abs/2510.04230),” arXiv:2510.04230, 2025。
[^think-multilingual]: Eleanor M. Lin and David Jurgens, “[Think Multilingual, Not Harder: A Data-Efficient Framework for Teaching Reasoning Models to Code-Switch](https://arxiv.org/abs/2604.15490),” arXiv:2604.15490, 2026。
[^pcs-2026]: Zhijun Wang et al., “[Efficient Multilingual Reasoning Transfer via Progressive Code-Switching](https://arxiv.org/abs/2607.00485),” arXiv:2607.00485, 2026。
[^curemed]: Eric Onyame et al., “[CURE-Med: Curriculum-Informed Reinforcement Learning for Multilingual Medical Reasoning](https://aclanthology.org/2026.acl-long.1416/),” ACL, 2026。
[^langmix]: Mingyang Wang et al., “[Language Mixing in Reasoning Language Models: Patterns, Impact, and Internal Causes](https://arxiv.org/abs/2505.14815),” arXiv:2505.14815, 2025。
[^mixed-docs]: Jiandong Shao et al., “[The Role of Mixed-Language Documents for Multilingual Large Language Model Pretraining](https://aclanthology.org/2026.acl-long.1706/),” ACL, 2026。
[^lost-mix]: Amr Mohamed et al., “[Lost in the Mix: Evaluating LLM Understanding of Code-Switched Text](https://aclanthology.org/2026.acl-long.2080/),” ACL, 2026。
[^ola]: Juhyun Oh et al., “[OLA: Output Language Alignment in Code-Switched LLM Interactions](https://aclanthology.org/2026.acl-long.2162/),” ACL, 2026。
