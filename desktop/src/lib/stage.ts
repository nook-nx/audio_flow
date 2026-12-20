// 阶段映射：job.stage 由后端节点回调实时推（brief→codes→render→review / master）。
// 气泡里的进度卡和工作台侧栏共用同一份，避免两边对阶段的判断对不上。
//
// 流程按「后端真实会跑哪些节点」推，而不是每个动作套一张固定表：
//   start  → brief → codes → render → review（母带是单列的 master 动作，不在里面）
//   demo   → 没词先 lyrics，再 brief → codes → render → review
//   tune   → 从被改的节点起重跑下游（brief: brief→codes→render→review；
//            codes: codes→render→review；render: render→review；review: 只跑 review；
//            master: master）；rerun_downstream=false 时只跑那一个节点
//   master → master；lyrics → lyrics；stems → stems
import type { JobRow } from './types'

export const STAGE_LABEL: Record<string, string> = {
  produce: '整曲制作',
  brief: '理解需求',
  codes: '生成乐谱',
  render: '渲染音频',
  review: '质检',
  master: '母带处理',
  lyrics: '写词',
  demo: '出小样',
  stems: '分轨',
  tune: '改版',
}

/** 每个阶段具体在干什么：给「当前渲染进度」一句可读的说明，不编百分比。 */
export const STAGE_HINT: Record<string, string> = {
  produce: '按节点依次推进：理解需求 → 生成乐谱 → 渲染 → 质检',
  brief: '锁定词 / 风格 / 速度 / 时长',
  codes: '4B LM 生成 audio codes',
  render: 'XL SFT BF16 吃 codes 渲染整曲',
  review: 'ASR / 交付指标 / 频谱质检',
  master: '母带 EQ + 响度达标',
  lyrics: '文案模型写词',
  demo: '写词 → 渲染 → 质检，出一版小样',
  stems: '拆分人声与伴奏',
  tune: '只改指定节点，下游按缓存自动重跑',
}

const BASE_FLOW = ['brief', 'codes', 'render', 'review']
const TUNE_CHAINS: Record<string, string[]> = {
  brief: ['brief', 'codes', 'render', 'review'],
  codes: ['codes', 'render', 'review'],
  render: ['render', 'review'],
  review: ['review'],
  master: ['master'],
}

function normStage(raw: string): string {
  const value = String(raw || '').trim()
  return value.startsWith('tune:') ? value.slice(5) : value
}

/** 这次 action 按真实执行路径该经过哪些节点（还没开始跑时的完整流程）。 */
export function flowFor(job: JobRow): string[] {
  const params = (job.params || {}) as Record<string, unknown>
  const action = job.action || ''
  if (action === 'tune') {
    const node = String(params.node || 'brief')
    if (params.rerun_downstream === false) return [node]
    return [...(TUNE_CHAINS[node] || [node])]
  }
  if (action === 'master') return ['master']
  if (action === 'lyrics') return ['lyrics']
  if (action === 'stems') return ['stems']
  if (action === 'demo') {
    // 已有词就不写词：和后端 _run_demo 的判断一致
    return params.lyrics ? [...BASE_FLOW] : ['lyrics', ...BASE_FLOW]
  }
  const stop = String(params.stop_after || '')
  if (stop && BASE_FLOW.includes(stop)) return BASE_FLOW.slice(0, BASE_FLOW.indexOf(stop) + 1)
  return [...BASE_FLOW]
}

export interface ResolvedStage {
  /** 这次任务会经过的节点序列（按真实上报校正过） */
  flow: string[]
  /** 后端原始 stage（可能带 tune: 前缀） */
  raw: string
  /** 去掉 tune: 前缀后的节点名 */
  norm: string
  /** 当前节点在 flow 里的下标 */
  cur: number
  /** 当前阶段的中文名 */
  label: string
}

/**
 * 真实 stage 不在预设流程里（如 demo 开头先写词）就把它插到最前当第一步；
 * 还没有 stage（刚起跑）时点亮第一个节点，表示「从这开始」。
 */
export function resolveStage(job: JobRow): ResolvedStage {
  let flow = flowFor(job)
  const raw = String(job.stage || '').trim()
  const norm = normStage(raw)

  // 有 stage_log 时按第一次真实上报的节点校正流程：
  // 例如 demo 参数里没词但 brief 里已有词 → 后端不会报 lyrics，流程就别显示「写词」。
  const first = normStage((job.stage_log || [])[0]?.stage || '')
  if (first && flow.includes(first) && flow[0] !== first) {
    flow = flow.slice(flow.indexOf(first))
  }

  if (norm && !flow.includes(norm)) flow.unshift(norm)
  const cur = norm ? flow.indexOf(norm) : 0
  const label = raw
    ? STAGE_LABEL[norm] || raw
    : job.status === 'queued'
      ? '排队中'
      : '准备开工'
  return { flow, raw, norm, cur, label }
}

export interface NodeTime {
  startAt: number
  /** null = 还在跑（或没跑完） */
  endAt: number | null
}

/**
 * 把后端的 stage_log 翻成「节点 → 起止时间」。
 * 每个节点结束于下一个节点开始的时刻（事件驱动，不用猜）；
 * 最后一个节点没结束时间：running 的由前端用 now 走秒，结束的用 finished_at 补。
 * 旧任务没有 stage_log 时返回空 Map，调用方自然退化成只显示状态。
 */
export function nodeTimes(job: JobRow): Map<string, NodeTime> {
  const map = new Map<string, NodeTime>()
  const log = (job.stage_log || []).filter((entry) => entry && entry.stage)
  log.forEach((entry, index) => {
    const next = log[index + 1]
    const endAt = next ? next.at : (job.status === 'running' ? null : (job.finished_at || null))
    map.set(entry.stage, { startAt: entry.at, endAt })
  })
  // 定稿：同一个节点重复上报只留第一次（后端已去重，这里兜一层旧数据）
  return map
}

/** 引擎阶段文案（render/codes 报的 detail）翻成人话；认不出的原样返回。 */
export function detailLabel(detail?: string): string {
  const raw = String(detail || '').trim()
  if (!raw) return ''
  if (raw === 'queued') return '排队中'
  if (raw === 'running') return '生成中'
  if (/^Preparing inputs/i.test(raw)) return '准备输入'
  if (/^Generating music/i.test(raw)) return '扩散生成整曲'
  if (/^Decoding audio/i.test(raw)) return 'VAE 解码音频'
  if (/^Preparing audio data/i.test(raw)) return '整理音频数据'
  return raw
}