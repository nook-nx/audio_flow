import { useEffect, useState } from 'react'
import { AudioLines, Check, Square, X } from 'lucide-react'
import type { JobRow, Project, QueueSnapshot } from '@/lib/types'
import { STAGE_HINT, STAGE_LABEL, detailLabel, nodeTimes, resolveStage } from '@/lib/stage'
import { ACTION_LABEL, STATUS_LABEL } from './JobChip'
import { fmtTime } from '@/lib/format'
import { cn } from '@/lib/cn'

interface Props {
  project: Project | null
  snapshot: QueueSnapshot | null
  onCancel: (job: JobRow) => void
  onRetry?: (job: JobRow) => void
}

/**
 * 右侧工作台：把「正在跑 / 排队 / 最近」从聊天流里拆出来钉在这里。
 * 聊天怎么滚都不影响它——当前跑到哪个节点、跑了多久，永远一眼看得到。
 */

const PARAM_LABEL: Record<string, string> = {
  style: '风格',
  bpm: '速度',
  seed: '种子',
  duration: '时长',
  steps: '步数',
  guidance: '引导',
  shift: 'Shift',
  use_adg: 'ADG',
  cover_strength: 'Cover 强度',
}

function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    if (!active) return
    setNow(Date.now() / 1000)
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000)
    return () => window.clearInterval(timer)
  }, [active])
  return now
}

function liveElapsed(job: JobRow, nowSec: number): number {
  const base = job.elapsed || 0
  if (job.status !== 'running') return base
  if (job.started_at && job.started_at > 0) return Math.max(base, nowSec - job.started_at)
  return base
}

function titleOf(job: JobRow, project: Project | null): string {
  const hit = project?.songs?.find((song) => song.id === job.song_id)
  const fromParams = String((job.params as Record<string, unknown> | undefined)?.title || '')
  return hit?.title || fromParams || '未命名歌曲'
}

function jobFacts(job: JobRow): string[] {
  const params = (job.params || {}) as Record<string, unknown>
  const facts: string[] = []
  if (job.action === 'tune') {
    const node = String(params.node || '')
    if (node) facts.push(`改 ${STAGE_LABEL[node] || node}`)
    const changed = Object.keys((params.params || {}) as Record<string, unknown>)
    if (changed.length) facts.push(changed.map((key) => PARAM_LABEL[key] || key).join(' / '))
    return facts
  }
  if (params.target_voice) facts.push(String(params.target_voice))
  if (params.bpm) facts.push(`${params.bpm} BPM`)
  if (params.duration) facts.push(fmtTime(Number(params.duration)))
  if (params.seed) facts.push(`seed ${params.seed}`)
  return facts
}

function SectionLabel({ children, extra }: { children: string; extra?: string }) {
  return (
    <div className="mb-2 flex items-baseline gap-2 px-1">
      <span className="text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">{children}</span>
      {extra && <span className="num text-[10px] text-muted-foreground/55">{extra}</span>}
    </div>
  )
}

function RunningCard({ job, project, now, onCancel }: {
  job: JobRow
  project: Project | null
  now: number
  onCancel: (job: JobRow) => void
}) {
  const { flow, cur, norm, label } = resolveStage(job)
  const elapsed = liveElapsed(job, now)
  const running = job.status === 'running'
  const queued = job.status === 'queued'
  const stopping = running && Boolean(job.cancel_requested)
  const hint = STAGE_HINT[norm] || STAGE_HINT[job.action] || ''
  const facts = jobFacts(job)
  // 每个节点的真实起止时间（来自后端 stage_log）；当前节点用 now 走秒。
  const times = nodeTimes(job)
  const activeTime = times.get(norm)
  const activeElapsed = activeTime ? Math.max(0, now - activeTime.startAt) : elapsed
  const progress = typeof job.progress === 'number'
    ? Math.max(0, Math.min(1, job.progress))
    : null
  const detail = detailLabel(job.detail)

  return (
    <div className="card-float overflow-hidden">
      <div className="flex items-start gap-2.5 px-4 pb-3 pt-3.5">
        <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center bg-[hsl(var(--volt)/0.14)] text-accent">
          <AudioLines className="h-3.5 w-3.5" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex items-baseline gap-1.5">
            <span className="shrink-0 text-[13px] font-semibold text-foreground/95">
              {ACTION_LABEL[job.action] || job.action}
            </span>
            <span className="truncate text-[11px] text-muted-foreground">{titleOf(job, project)}</span>
          </div>
          <div className="mt-1 flex items-center gap-1.5">
            <span className={cn(
              'h-1.5 w-1.5 shrink-0 rounded-full',
              queued ? 'bg-muted-foreground/60' : stopping ? 'bg-magenta' : 'animate-pulse bg-accent',
            )} />
            <span className={cn('truncate text-[11px]', stopping ? 'text-magenta' : 'text-foreground/80')}>
              {queued
                ? `排队中 · 第 ${job.position || 1} 位`
                : stopping
                  ? `正在中断 · 等「${label}」的引擎停下`
                  : `正在${label} · 第 ${Math.min(cur + 1, flow.length)}/${flow.length} 步`}
            </span>
          </div>
        </div>
        <span className="num shrink-0 pt-0.5 text-right text-[13px] font-semibold tabular-nums text-accent">
          {fmtTime(elapsed)}
        </span>
      </div>

      <div className="px-4 pb-3">
        <ol>
          {flow.map((node, index) => {
            const done = running && index < cur
            const active = running && index === cur
            const stat = times.get(node)
            const span = stat && stat.endAt ? Math.max(0, stat.endAt - stat.startAt) : null
            return (
              <li key={node} className="flex gap-2.5">
                <div className="flex flex-col items-center">
                  <span className={cn(
                    'mt-[2px] flex h-4 w-4 shrink-0 items-center justify-center',
                    done && 'bg-[hsl(var(--volt)/0.16)] text-accent',
                    active && 'bg-accent text-accent-foreground',
                    !done && !active && 'bg-secondary text-muted-foreground/40',
                  )}>
                    {done
                      ? <Check className="h-2.5 w-2.5" />
                      : active
                        ? <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-current" />
                        : <span className="h-1 w-1 rounded-full bg-current" />}
                  </span>
                  {index < flow.length - 1 && (
                    <span className={cn('my-0.5 w-px flex-1', done ? 'bg-accent/45' : 'bg-secondary')} />
                  )}
                </div>
                <div className={cn('min-w-0 flex-1', index === flow.length - 1 ? 'pb-0' : 'pb-2.5')}>
                  <div className="flex items-baseline gap-1.5">
                    <span className={cn(
                      'shrink-0 text-xs leading-4',
                      active ? 'font-medium text-accent' : done ? 'text-foreground/80' : 'text-muted-foreground/55',
                    )}>
                      {STAGE_LABEL[node] || node}
                    </span>
                    {done && (
                      <span className="num text-[10px] text-muted-foreground/55">
                        完成{span !== null && span >= 1 ? ` · ${fmtTime(span)}` : ''}
                      </span>
                    )}
                    {active && <span className="text-[10px] text-accent/90">进行中</span>}
                    {active && (
                      <span className="num ml-auto shrink-0 text-[10px] tabular-nums text-accent">
                        {fmtTime(activeElapsed)}
                        {progress !== null ? ` · ${Math.round(progress * 100)}%` : ''}
                      </span>
                    )}
                  </div>
                  {active && progress !== null && (
                    <div className="mt-1.5 h-[3px] w-full overflow-hidden bg-secondary">
                      <div
                        className="h-full bg-accent transition-[width] duration-500 ease-out"
                        style={{ width: `${Math.max(2, Math.round(progress * 100))}%` }}
                      />
                    </div>
                  )}
                  {active && (detail || hint) && (
                    <div className="mt-1 text-[10px] leading-snug text-muted-foreground">
                      {detail || hint}
                    </div>
                  )}
                </div>
              </li>
            )
          })}
        </ol>
      </div>

      {(facts.length > 0 || queued || running) && (
        <div className="flex flex-wrap items-center gap-1.5 bg-[hsl(var(--surface-2))] px-4 py-2.5">
          {facts.map((fact) => (
            <span key={fact} className="max-w-full truncate bg-secondary/70 px-2 py-0.5 text-[10px] text-foreground/75">
              {fact}
            </span>
          ))}
          {queued && (
            <button
              className="ml-auto flex items-center gap-1 px-1.5 py-0.5 text-[10px] text-muted-foreground transition-colors hover:text-magenta"
              onClick={() => onCancel(job)}
            >
              <X className="h-3 w-3" />
              撤单
            </button>
          )}
          {running && (
            <button
              className={cn(
                'ml-auto flex items-center gap-1 px-2 py-0.5 text-[10px] transition-colors',
                stopping
                  ? 'cursor-default bg-[hsl(var(--magenta)/0.10)] text-magenta/80'
                  : 'bg-secondary/70 text-foreground/80 hover:bg-[hsl(var(--magenta)/0.14)] hover:text-magenta',
              )}
              disabled={stopping}
              title={stopping ? '中断指令已发出，等引擎子进程退出' : '中断这次任务：杀掉引擎子进程，没跑完的步骤作废，之前出的版本不受影响'}
              onClick={() => onCancel(job)}
            >
              <Square className="h-2.5 w-2.5" fill="currentColor" />
              {stopping ? '正在中断…' : '中断'}
            </button>
          )}
        </div>
      )}
    </div>
  )
}

export function StudioPanel({ project, snapshot, onCancel, onRetry }: Props) {
  const running = snapshot?.running || null
  const queued = snapshot?.queue || []
  // 正常情况下 running 有值；罕见地只剩排队（running 刚结束还没轮转）时拿队首当当前任务。
  const lead = running || queued[0] || null
  const rest = running ? queued : queued.slice(1)
  const busy = Boolean(lead)
  const now = useNow(busy)

  // 最近：倒着取最新的几条终态任务（running/queued 已在上面单独展示）。
  const recent = [...(snapshot?.recent || [])]
    .reverse()
    .filter((job) => job.status === 'done' || job.status === 'failed' || job.status === 'cancelled')
    .slice(0, 6)

  return (
    <aside className="flex w-[312px] shrink-0 flex-col bg-[hsl(var(--surface-2))]">
      <div className="flex items-baseline justify-between px-5 pb-1 pt-5">
        <span className="text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">工作台</span>
        <span className="num text-[10px] text-muted-foreground/55">
          {project ? `${project.songs.length} 首歌` : ''}
        </span>
      </div>

      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 pb-6 pt-3">
        {/* 正在跑：当前任务 + 队列位次，永远钉在视野里 */}
        <section>
          <SectionLabel extra={rest.length ? `另有 ${rest.length} 条排队` : undefined}>
            正在跑
          </SectionLabel>
          {lead ? (
            <RunningCard job={lead} project={project} now={now} onCancel={onCancel} />
          ) : (
            <div className="card-float px-4 py-4">
              <div className="flex items-center gap-2 text-xs text-foreground/80">
                <span className="h-1.5 w-1.5 rounded-full bg-muted-foreground/50" />
                现在空闲
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-muted-foreground">
                在制作台说一句要做什么。任务一开跑，这里会实时显示跑到哪个节点、已经跑了多久。
              </p>
            </div>
          )}
          {rest.length > 0 && (
            <div className="mt-2 space-y-1.5">
              {rest.map((job, index) => (
                <div key={job.id} className="flex items-center gap-2 bg-[hsl(var(--surface-3))] px-3 py-2">
                  <span className="num w-4 shrink-0 text-center text-[10px] text-muted-foreground">{job.position ?? index + 1}</span>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[11px] text-foreground/85">
                      {ACTION_LABEL[job.action] || job.action} · {titleOf(job, project)}
                    </div>
                    <div className="text-[10px] text-muted-foreground">等前面的任务收工</div>
                  </div>
                  <button
                    className="flex h-5 w-5 shrink-0 items-center justify-center bg-secondary/70 text-muted-foreground transition-colors hover:text-magenta"
                    title="撤掉这条排队"
                    onClick={() => onCancel(job)}
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 最近：这个工程最近几次任务的结果，留着对账 */}
        {recent.length > 0 && (
          <section>
            <SectionLabel>最近</SectionLabel>
            <div className="card-float px-2 py-1.5">
              {recent.map((job) => (
                <div key={job.id} className="flex items-center gap-2 px-1.5 py-1.5">
                  <span className={cn(
                    'h-1.5 w-1.5 shrink-0 rounded-full',
                    job.status === 'done' && 'bg-accent',
                    job.status === 'failed' && 'bg-destructive',
                    job.status === 'cancelled' && 'bg-muted-foreground/45',
                  )} />
                  <span className="shrink-0 text-[11px] text-foreground/80">
                    {ACTION_LABEL[job.action] || job.action}
                  </span>
                  <span className="min-w-0 flex-1 truncate text-[11px] text-muted-foreground">
                    {titleOf(job, project)}
                  </span>
                  {job.status === 'failed' && onRetry && (
                    <button
                      onClick={() => onRetry(job)}
                      title={job.error || '按原来的参数再跑一次'}
                      className="shrink-0 bg-secondary/70 px-1.5 py-0.5 text-[10px] text-foreground/75 transition-colors hover:text-accent"
                    >
                      重试
                    </button>
                  )}
                  <span
                    className={cn(
                      'num shrink-0 text-[10px] tabular-nums',
                      job.status === 'failed' ? 'text-destructive' : 'text-muted-foreground/70',
                    )}
                    title={STATUS_LABEL[job.status] || job.status}
                  >
                    {job.status === 'failed'
                      ? '失败'
                      : job.status === 'cancelled'
                        ? '已中断'
                        : fmtTime(job.elapsed || 0)}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </aside>
  )
}