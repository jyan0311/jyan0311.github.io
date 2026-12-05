# Obsidian × 个人主页 × GitHub：个人 IP 工作系统

目标：Obsidian 负责高效生产，个人主页负责对外品牌，GitHub 负责证据与入口。  
**Notion 不进入主链路**（最多做协作看板）。

---

## 1. 一张图记住分工

```text
Obsidian                          个人主页                         GitHub
────────────────────────────────  ──────────────────────────────  ────────────────
每天写 / 实验碎记 / 论文摘录       研究品牌 + polished 公开笔记      Profile 名片
按研究线归档                       research.ts 当前研究线            代码与复现仓库
status: inbox→seed→draft→polished  只发值得被人引用的内容            README 链回主页
```

发布规则：**只有 `polished`（或明确标记可公开的 `seed`）才上主页。**

---

## 2. Obsidian 文件夹模板（对齐主页研究线）

把 vault 里新建/逐步迁到下面结构即可。旧的 `【科研】量化交易/...` 先留着，**新笔记按新结构写**，旧笔记慢慢挪。

```text
00-Inbox/                          # 所有闪念先扔这里，当天或隔天分流
10-Tracks/                         # ★ 对外 IP 的三条主线（对齐首页「当前研究」）
  01-cross-lingual-distill/        # 跨语言蒸馏与推理迁移
  02-quant-alpha/                  # LLM 驱动的因子挖掘
  03-research-agents/              # 研究型多智能体
20-Topics/                         # 发布到站点时的主题文件夹（对齐 src/content/posts）
  llm-research/
  quant-research/
  qlib-backtest/
  multi-agent/
  paper-reading/
  competition/
  essays/
30-Projects/                       # 有明确交付物的项目（实习、比赛、论文代码）
40-Publish-Queue/                  # 已 polished、等待推进主页的清单笔记
90-Templates/                      # 本仓库 docs/obsidian-templates/ 拷过来
99-Meta/
  IP看板.md                        # 本周公开产出目标
  研究线映射.md                    # track ↔ 站点路径对照（可复制下文）
```

### 研究线 ↔ 站点映射

| Obsidian `track` | 首页研究线 | 默认站点 `topic` |
|------------------|------------|------------------|
| `cross-lingual-distill` | 跨语言蒸馏与推理迁移 | `llm-research` |
| `quant-alpha` | LLM 驱动的因子挖掘 | `quant-research`（工程向可改 `qlib-backtest`） |
| `research-agents` | 研究型多智能体 | `multi-agent`（偏评测/金融可改 `llm-research`） |

---

## 3. 统一属性（Properties / YAML）

每条**可能公开**的笔记都用同一套字段。可直接用 Obsidian Properties，或 YAML frontmatter。

```yaml
---
title: ""
description: ""          # 一句话：这篇解决什么问题 / 为什么以后还要看
date: YYYY-MM-DD
track: cross-lingual-distill   # 三选一，见上表
topic: llm-research            # 站点一级目录
series: ""                     # 系列名，可空
status: inbox                  # inbox | seed | draft | polished
publish: false                 # true = 允许进个人主页
featured: false
tags: []
site_slug: ""                  # 例：llm-research/verl-opd-implementation
github_repo: ""                # 相关代码仓，可空
---
```

### `status` 怎么用

| 状态 | 含义 | 是否上主页 |
|------|------|------------|
| `inbox` | 刚写下，还没归类 | 否 |
| `seed` | 有价值的原始材料，结构未重写 | 默认否；极少数可公开 |
| `draft` | 结构清楚，论证/图/引用未收尾 | 否 |
| `polished` | 可被外人阅读、可引用 | 是（且 `publish: true`） |

---

## 4. 三种笔记模板（见 `docs/obsidian-templates/`）

拷到 Obsidian 的 `90-Templates/`：

1. `T-研究笔记.md` — 默认研究笔记（综述、方法、工程笔记）
2. `T-实验复盘.md` — 一次实验/失败诊断
3. `T-论文阅读.md` — 论文精读与可复现命令

Obsidian 里建议：开启 **Templates** 核心插件，或用 Templater；快捷键新建时选模板。

---

## 5. 日常节奏（高效版）

**当天**
1. 闪念 → `00-Inbox/`
2. 能归线的立刻移入 `10-Tracks/<线>/`，填 `track` + `status: seed`

**每周一次（IP 维护，30–60 分钟）**
1. 打开 `99-Meta/IP看板.md`
2. 从各 track 挑 **1 篇** 升到 `draft` 或 `polished`
3. `polished` + `publish: true` → 移到/复制进站点 `src/content/posts/<topic>/...`
4. 若改变「当前在做什么」→ 改站点 `src/data/research.ts`
5. GitHub Profile / 仓库 README 只链主页正式文，不链 Obsidian

**不要做的事**
- 同一篇在 Notion 再写一版
- 用 tags 代替 `track` / `topic`
- 把所有 inbox 都公开

---

## 6. 发布到个人主页时的检查清单

- [ ] `status: polished` 且 `publish: true`
- [ ] `title` 形如 `领域｜具体问题`
- [ ] `description` 写给 3 个月后的自己
- [ ] `topic` 对应 `src/content/posts/` 下已有一级目录
- [ ] `site_slug` 已想好，路径无空格
- [ ] 图片进文章旁 `images/`，正文里用相对路径
- [ ] `source` 保留 Obsidian 原路径，方便回溯
- [ ] 若挂在某条首页研究线下 → 把 slug 加进 `research.ts` 的 `relatedSlugs`

---

## 7. Obsidian 推荐检索（Bases / 搜索）

可用核心搜索或 Dataview（若你装了）：

```dataview
TABLE track, status, date
FROM "10-Tracks"
WHERE status = "draft" OR status = "polished"
SORT date DESC
```

```dataview
LIST
FROM "10-Tracks"
WHERE publish = true AND status = "polished"
```

Publish Queue 也可以只放链接笔记，专门列「本周要推上主页」的 1–3 篇。

---

## 8. 和现有材料怎么过渡

你现在大量内容在 `【科研】量化交易/` 等旧目录：

1. **不强制搬家**：旧笔记继续搜得到即可  
2. **新笔记全部进 `10-Tracks/`**  
3. 某篇要上主页时，再整理 frontmatter 并写入 `src/content/posts/`（可用现有 `scripts/import-obsidian-quant-notes.mjs` 思路扩展）  
4. 首页三条线优先供粮：蒸馏 / 因子 / 多智能体 —— 其余主题进 `20-Topics/` 即可  

这样个人 IP 对外始终清晰：**三条研究线 + 一套公开笔记库 + GitHub 证据。**
