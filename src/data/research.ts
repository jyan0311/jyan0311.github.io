/**
 * 首页「当前研究」与个人品牌配置。
 * 改这里就能更新落地页标题区与研究展示，不必碰页面结构。
 */
export type ResearchTrack = {
  id: string;
  title: string;
  status: 'active' | 'exploring' | 'paused';
  question: string;
  summary: string;
  keywords: string[];
  /** 对应 content/posts 下的 slug，例如 llm-research/code-switching */
  relatedSlugs: string[];
};

export const siteIdentity = {
  brand: '杨几安',
  name: 'JiAn Yang',
  role: 'Monash · AI Research',
  title: 'JiAn Yang · 研究主页',
  description:
    '杨几安的研究主页：展示当前在推进的 LLM 蒸馏、跨语言推理与量化研究，并用公开笔记记录实验与复盘。',
  github: 'https://github.com/jyan0311',
  location: 'Melbourne / Remote',
  availability: 'Open to research collab',
  tagline: '当前在推进的问题，比已经写完的笔记更重要。',
  heroLead: '研究，被摊开成可追踪的工作台。',
  heroBody:
    '我做 LLM 蒸馏、跨语言推理和量化研究。这个主页不是静态简历，而是我正在推进的问题、进展，以及背后的实验笔记。',
  rotatingFocus: [
    '跨语言蒸馏 · OPD / Code-Switching',
    'LLM 驱动的 Alpha 因子挖掘',
    '研究型多智能体与证据链',
    'verl 上的可复现蒸馏实验',
  ],
  stack: ['Python', 'PyTorch', 'verl', 'Qlib', 'LLM Distillation', 'Astro'],
  links: [
    { label: 'GitHub', href: 'https://github.com/jyan0311' },
    { label: 'Notes', href: '#notes' },
    { label: 'Collections', href: '/collections' },
  ],
};

export const researchTracks: ResearchTrack[] = [
  {
    id: 'cross-lingual-distill',
    title: '跨语言蒸馏与推理迁移',
    status: 'active',
    question: '英语中心化的推理能力，怎样更稳地迁到低资源语言？',
    summary:
      '围绕 OPD、语码切换与跨语言蒸馏，梳理从目标函数到 verl 工程实现的完整链路，并对照医疗/数学等场景里的失效边界。',
    keywords: ['OPD', 'Code-Switching', 'verl', '低资源语言'],
    relatedSlugs: [
      'llm-research/cross-lingual-reasoning-distillation',
      'llm-research/code-switching',
      'llm-research/on-policy-distillation',
      'llm-research/verl-opd-implementation',
      'llm-research/cure-med',
    ],
  },
  {
    id: 'quant-alpha',
    title: 'LLM 驱动的因子挖掘',
    status: 'active',
    question: '搜索、变异与回测反馈，怎样组成可复现的 Alpha 发现流程？',
    summary:
      '从遗传规划、质量多样性搜索到 LLM-MCTS / Agent 框架，整理因子生成、评估与 Qlib 回测中的关键陷阱。',
    keywords: ['Alpha', 'Qlib', 'MCTS', 'Agent'],
    relatedSlugs: [
      'quant-research/schema-alpha/agent-factor-mining-primer',
      'quant-research/factorengine',
      'paper-reading/alphaagent',
      'quant-research/quantaalpha-code-review',
    ],
  },
  {
    id: 'research-agents',
    title: '研究型多智能体',
    status: 'exploring',
    question: '金融与投研场景里，智能体如何给出可核验的证据链？',
    summary:
      '关注 Deep Research / 交易多智能体系统的时间截断、工具调用与评估契约，避免只产出长报告却无法复验。',
    keywords: ['Multi-Agent', 'FinanceHarness', 'Evidence'],
    relatedSlugs: [
      'llm-research/finance-harness',
      'multi-agent/open-source-projects',
      'multi-agent/multi-agent-learning',
    ],
  },
];

export const statusLabel: Record<ResearchTrack['status'], string> = {
  active: '推进中',
  exploring: '探索中',
  paused: '暂缓',
};
