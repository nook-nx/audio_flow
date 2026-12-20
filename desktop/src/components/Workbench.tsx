import { useEffect, useMemo, useRef, useState } from 'react'
import type { MouseEvent } from 'react'
import {
  AudioLines,
  Check,
  ChevronRight,
  Copy,
  Disc3,
  History,
  Loader2,
  MicVocal,
  Music2,
  Pause,
  PenLine,
  Play,
  SendHorizonal,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Square,
  X,
  type LucideIcon,
} from 'lucide-react'
import type { JobRow, MessageRow, NowPlaying, Option, Project, QueueSnapshot, SongState } from '@/lib/types'
import * as api from '@/lib/api'
import { StudioPanel } from './StudioPanel'
import { Textarea } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/cn'
import { fmtStamp, fmtTime } from '@/lib/format'
import type { PlayerState } from './WorksView'

/**
 * 主工作区「制作台」：不是聊天页。
 *   左：作品栏（切歌 / 去曲库·后期·声音工坊·设置）
 *   中：当前作品的舞台（设定、试听、词稿）+ 制作人本轮提案 + 输入台
 *   右：工作台（实时进度，StudioPanel）
 * 历史对话收进「创作记录」抽屉——要看过程能翻，但主页面不堆气泡。
 */

type NavId = 'works' | 'post' | 'voice' | 'settings'

const NAV: { id: NavId; label: string; icon: LucideIcon }[] = [
  { id: 'works', label: '曲库', icon: Disc3 },
  { id: 'post', label: '后期', icon: SlidersHorizontal },
  { id: 'voice', label: '声音工坊', icon: MicVocal },
  { id: 'settings', label: '设置', icon: Settings2 },
]

// 空态示例：每句都能被对话解析成「写一首」并落一个干净的歌名（点一下就能开工）。
const IDEAS = [
  '写一首夏天的歌，有点怀旧，不要太甜',
  '写一首适合深夜开车的歌，慢一点、带点合成器',
  '写一首关于没说完的感情的歌，安静一点，钢琴打底',
  '写一首民谣，木吉他打底，安静一点',
]

const NODE_ORDER = ['brief', 'codes', 'render', 'review', 'master'] as const

function nodeTone(status?: string): string {
  if (!status) return 'bg-secondary'
  if (status === 'approved' || status === 'done') return 'bg-accent'
  if (status === 'stale') return 'bg-muted-foreground/30'
  if (status === 'blocked' || status === 'failed') return 'bg-magenta/80'
  return 'bg-muted-foreground/55'
}

function stateText(song: SongState, running: boolean): string {
  if (running) return '正在制作'
  const nodes = song.nodes || {}
  if (nodes.master === 'approved') return '母带完成'
  if (nodes.review === 'blocked') return '待处理质检'
  if (nodes.review === 'approved') return `成品 v${song.versions || 1}`
  if (nodes.render === 'approved') return '待质检'
  if (Object.values(nodes).some((value) => value === 'stale')) return '有修改待重出'
  if (Object.keys(nodes).length) return '草稿'
  return '新歌'
}

/** 消息时间：后端存秒，乐观插入的是毫秒，统一成秒再格式化。 */
function clock(at?: number): string {
  if (!at || !Number.isFinite(at)) return ''
  return fmtStamp(at > 1e12 ? at / 1000 : at)
}

export interface LyricSection {
  label: string
  lines: string[]
}

/** 把词稿切成段落：[Verse 1] 这类独占一行的标签就是段标题，其余行按顺序归段。 */
export function parseSections(text: string): LyricSection[] {
  const sections: LyricSection[] = []
  let current: LyricSection | null = null
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.trim()
    if (!line) continue
    const match = /^\[([^\]]+)\]$/.exec(line)
    if (match) {
      current = { label: match[1].trim(), lines: [] }
      sections.push(current)
      continue
    }
    if (!current) {
      current = { label: '', lines: [] }
      sections.push(current)
    }
    current.lines.push(line)
  }
  return sections.filter((section) => section.label || section.lines.length)
}

function latestExchange(messages: MessageRow[]): { user?: MessageRow; reply?: MessageRow } {
  let replyIdx = -1
  let userIdx = -1
  for (let i = messages.length - 1; i >= 0 && (replyIdx < 0 || userIdx < 0); i -= 1) {
    const role = messages[i].role
    if (replyIdx < 0 && role === 'assistant') replyIdx = i
    if (userIdx < 0 && role === 'user') userIdx = i
  }
  // 用户刚说的话还没被回复（正在想/请求断了）：别拿上一轮的旧回复去配新问题。
  const reply = replyIdx > userIdx ? messages[replyIdx] : undefined
  const user = userIdx >= 0 ? messages[userIdx] : undefined
  return { user, reply }
}

/** 这首歌自己的最近一轮：制作人回复按 song_id 认，引用那句取它前面最近的一条用户消息。 */
function exchangeForSong(messages: MessageRow[], songId: string): { user?: MessageRow; reply?: MessageRow } {
  if (!songId) return {}
  let replyIdx = -1
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const row = messages[i]
    if (row.role === 'assistant' && row.song_id === songId) {
      replyIdx = i
      break
    }
  }
  if (replyIdx < 0) return {}
  let userIdx = -1
  for (let i = replyIdx - 1; i >= 0; i -= 1) {
    if (messages[i].role === 'user') {
      userIdx = i
      break
    }
  }
  return { user: userIdx >= 0 ? messages[userIdx] : undefined, reply: messages[replyIdx] }
}

/** 项目里最新一条用户消息：发送中「正在想…」时引用它。 */
function lastUserMessage(messages: MessageRow[]): MessageRow | undefined {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === 'user') return messages[i]
  }
  return undefined
}

interface ReviewWarning {
  code?: string
  area?: string
  severity?: string
  text?: string
}

const AREA_LABEL: Record<string, string> = {
  delivery: '交付',
  vocal: '人声',
  arrangement: '编曲',
  lyrics: '词',
  brief: '设定',
  review: '质检',
}

/** 质检没过：把真原因摆到舞台上（不是只写一句「待处理质检」让人猜）。 */
function ReviewNotice({ song }: { song: SongState }) {
  const [review, setReview] = useState<Record<string, unknown> | null>(null)
  useEffect(() => {
    let dead = false
    setReview(null)
    api.songReview(song.id)
      .then((data) => {
        if (!dead) setReview((data.review || null) as Record<string, unknown> | null)
      })
      .catch(() => {
        if (!dead) setReview(null)
      })
    return () => {
      dead = true
    }
  }, [song.id])
  const raw = (review?.warnings || review?.all_warnings || []) as ReviewWarning[]
  const warnings = raw.filter((item) => item && item.text && !(item as { resolved?: boolean }).resolved)
  if (!warnings.length) return null
  return (
    <section className="card-float border-l-2 border-magenta/70 px-5 py-4">
      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
        <span className="text-[10px] font-medium uppercase tracking-[0.2em] text-magenta">质检未通过</span>
        <span className="text-[11.5px] text-muted-foreground">这一版先别入库，处理完下面几条再定稿</span>
      </div>
      <ul className="mt-2.5 space-y-1.5">
        {warnings.map((warning, index) => (
          <li key={warning.code || index} className="flex gap-2 text-[12px] leading-relaxed text-foreground/85">
            <span
              className={cn(
                'mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full',
                warning.severity === 'blocking' ? 'bg-magenta' : 'bg-muted-foreground/60',
              )}
            />
            <span>
              <span className="mr-1.5 text-[10px] text-muted-foreground/70">
                {AREA_LABEL[warning.area || ''] || warning.area || '质检'}
              </span>
              {warning.text}
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-2.5 text-[11px] leading-relaxed text-muted-foreground/75">
        在下面跟制作人说一句「出母带，目标 -14 LUFS」重做一版母带；别的问题直接说改哪儿。
      </p>
    </section>
  )
}

// ── 左栏：作品 ─────────────────────────────────────────────

function SongRail({
  project,
  activeId,
  runningSongId,
  onPick,
  onNavigate,
}: {
  project: Project | null
  activeId: string
  runningSongId: string
  onPick: (sid: string) => void
  onNavigate: (id: NavId) => void
}) {
  const songs = project?.songs || []
  return (
    <aside className="flex w-[224px] shrink-0 flex-col bg-[hsl(var(--surface-2))]">
      <div className="px-5 pb-3 pt-5">
        <div className="text-[10px] font-medium uppercase tracking-[0.2em] text-muted-foreground/75">创作台</div>
        <div className="mt-1 truncate text-sm font-semibold text-foreground/95">{project?.title || '还没有工程'}</div>
        <div className="num mt-0.5 text-[10px] text-muted-foreground/60">
          {songs.length ? `${songs.length} 首作品` : '一句想法就能开一首新歌'}
        </div>
      </div>

      <div className="px-5 pb-1.5 pt-2 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/65">作品</div>
      <div className="min-h-0 flex-1 space-y-1 overflow-y-auto px-3 pb-3">
        {songs.length === 0 && (
          <div className="px-2 py-5 text-[11px] leading-relaxed text-muted-foreground/75">
            还没有作品。
            <br />
            在右边跟制作人说一句你想做什么歌。
          </div>
        )}
        {songs.map((song) => {
          const active = song.id === activeId
          const running = song.id === runningSongId
          return (
            <button
              key={song.id}
              onClick={() => onPick(song.id)}
              className={cn(
                'group flex w-full items-center gap-2.5 px-2.5 py-2 text-left transition-colors',
                active ? 'tint' : 'hover:bg-secondary/50',
              )}
            >
              <span
                className={cn(
                  'flex h-7 w-7 shrink-0 items-center justify-center transition-colors',
                  active
                    ? 'bg-accent text-accent-foreground'
                    : running
                      ? 'bg-[hsl(var(--volt)/0.14)] text-accent'
                      : 'bg-secondary/80 text-muted-foreground group-hover:text-foreground/80',
                )}
              >
                {running ? <AudioLines className="h-3.5 w-3.5 animate-pulse" /> : <Music2 className="h-3.5 w-3.5" />}
              </span>
              <span className="min-w-0 flex-1">
                <span className={cn('block truncate text-xs font-medium leading-tight', active ? 'text-accent' : 'text-foreground/90')}>
                  {song.title}
                </span>
                <span className="mt-1.5 flex items-center gap-1.5">
                  <span className="flex items-center gap-[3px]">
                    {NODE_ORDER.map((node) => (
                      <span key={node} className={cn('h-[3px] w-2', nodeTone(song.nodes?.[node]))} />
                    ))}
                  </span>
                  <span className="num truncate text-[10px] leading-none text-muted-foreground/70">
                    {stateText(song, running)}
                  </span>
                </span>
              </span>
            </button>
          )
        })}
      </div>

      <nav className="shrink-0 space-y-0.5 p-3 pt-2">
        {NAV.map((item) => (
          <button
            key={item.id}
            onClick={() => onNavigate(item.id)}
            className="group flex w-full items-center gap-2.5 px-2.5 py-2 text-left text-[11.5px] text-muted-foreground transition-colors hover:bg-secondary/60 hover:text-foreground"
          >
            <item.icon className="h-3.5 w-3.5" />
            {item.label}
            <ChevronRight className="ml-auto h-3 w-3 opacity-0 transition-opacity group-hover:opacity-100" />
          </button>
        ))}
      </nav>
    </aside>
  )
}

// ── 舞台：试听条 + 定稿入库 ─────────────────────────────────

function ListenBar({
  song,
  track,
  player,
  onPlay,
}: {
  song: SongState
  track: NowPlaying | null
  player: PlayerState
  onPlay: (url: string, title: string) => void
}) {
  const path = song.audio || song.render
  if (!path) return null
  return <ListenBarInner key={path} song={song} path={path} track={track} player={player} onPlay={onPlay} />
}

function ListenBarInner({
  song,
  path,
  track,
  player,
  onPlay,
}: {
  song: SongState
  path: string
  track: NowPlaying | null
  player: PlayerState
  onPlay: (url: string, title: string) => void
}) {
  const url = api.audioUrl(path)
  const active = track?.url === url
  const playing = active && player.playing
  const ratio = active ? Math.max(0, Math.min(1, player.progress || 0)) : 0
  // 定稿入库：人点头这一版才进曲库（旧聊天播放卡上的入口，搬到主舞台试听条上）。
  const [finalState, setFinalState] = useState<'idle' | 'saving' | 'done' | 'error'>(
    () => (api.isConfirmedPath(path) ? 'done' : 'idle'),
  )
  const [finalMsg, setFinalMsg] = useState('')

  useEffect(() => {
    if (finalState === 'done') return
    let dead = false
    api.studioLibraryCheck(path)
      .then((data) => {
        if (dead || !data.ok) return
        api.markConfirmedPath(path)
        setFinalState('done')
      })
      .catch(() => {})
    return () => {
      dead = true
    }
  }, [path, finalState])

  const finalize = async () => {
    if (finalState === 'saving' || finalState === 'done') return
    setFinalState('saving')
    setFinalMsg('')
    try {
      const res = await Promise.race([
        api.songConfirm({ project_id: song.id, audio: path, title: song.title }),
        new Promise<never>((_, reject) => {
          window.setTimeout(() => reject(new Error('等了 20 秒没回音，稍后再点一次')), 20_000)
        }),
      ])
      if (res.ok) {
        api.markConfirmedPath(path)
        setFinalState('done')
        setFinalMsg(res.message || '已入库')
      } else if (res.error === 'already') {
        api.markConfirmedPath(path)
        setFinalState('done')
        setFinalMsg(res.message || '已在库里')
      } else {
        setFinalState('error')
        setFinalMsg(res.message || '未能入库')
      }
    } catch (error) {
      setFinalState('error')
      setFinalMsg(error instanceof Error ? error.message : '入库失败')
    }
  }

  const seek = (event: MouseEvent<HTMLDivElement>) => {
    if (!active) return
    const rect = event.currentTarget.getBoundingClientRect()
    if (!rect.width) return
    player.onSeek(Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)))
  }
  return (
    <div className="card-float flex items-center gap-3.5 px-4 py-3.5">
      <button
        onClick={() => (active ? player.onToggle() : onPlay(url, song.title))}
        className="flex h-10 w-10 shrink-0 items-center justify-center bg-accent text-accent-foreground transition-transform hover:scale-[1.04]"
        aria-label={playing ? '暂停' : '播放'}
      >
        {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
      </button>
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-3">
          <span className="truncate text-xs font-medium text-foreground/90">
            {song.audio ? '母带成品' : '最新渲染'}
            <span className="ml-2 text-[10px] font-normal text-muted-foreground/70">
              {song.title} · v{song.versions || 1}
            </span>
          </span>
          <span className="num shrink-0 text-[11px] tabular-nums text-muted-foreground">
            {fmtTime(active ? player.current : 0)} / {fmtTime(active ? player.duration : 0)}
          </span>
        </div>
        <div
          onClick={seek}
          className={cn('mt-2 h-[4px] w-full bg-secondary', active ? 'cursor-pointer' : 'cursor-default')}
        >
          <div className="h-full bg-accent transition-[width] duration-150 ease-out" style={{ width: `${Math.round(ratio * 100)}%` }} />
        </div>
      </div>
      <div className="flex shrink-0 flex-col items-end gap-1">
        {finalState === 'done' ? (
          <span className="flex items-center gap-1 px-1 text-[10px] text-accent" title={finalMsg || '已收进曲库'}>
            <Check className="h-3 w-3" />
            已入库
          </span>
        ) : (
          <button
            onClick={finalize}
            disabled={finalState === 'saving'}
            title={finalState === 'error' ? finalMsg : '确认这一版，收进曲库'}
            className="bg-[hsl(var(--volt)/0.14)] px-2.5 py-1.5 text-[11px] font-medium leading-none text-accent transition-colors hover:bg-[hsl(var(--volt)/0.24)] disabled:opacity-60"
          >
            {finalState === 'saving' ? '入库中…' : '定稿入库'}
          </button>
        )}
        {finalState === 'error' && finalMsg && (
          <span className="max-w-[150px] truncate text-[10px] text-magenta" title={finalMsg}>
            {finalMsg}
          </span>
        )}
      </div>
    </div>
  )
}

// ── 舞台：词稿 ──────────────────────────────────────────────

function LyricsStage({
  song,
  onSend,
  onRefresh,
}: {
  song: SongState
  onSend: (text: string) => void
  onRefresh: () => void
}) {
  const text = song.lyrics || ''
  const sections = useMemo(() => parseSections(text), [text])
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(text)
  const [saving, setSaving] = useState(false)
  const [note, setNote] = useState('')
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    setEditing(false)
    setDraft(text)
    setNote('')
    setCopied(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [song.id])

  useEffect(() => {
    if (!editing) setDraft(text)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    } catch {
      /* 剪贴板不可用就算了 */
    }
  }

  const save = async () => {
    const next = draft.trim()
    if (!next || saving) return
    setSaving(true)
    setNote('')
    try {
      await api.updateLyrics(song.id, next)
      setEditing(false)
      onRefresh()
    } catch (error) {
      setNote(`没存上：${(error as Error).message}`)
    } finally {
      setSaving(false)
    }
  }

  const lineCount = text.split(/\r?\n/).filter((line) => line.trim()).length
  const labeled = sections.filter((section) => section.label).length

  return (
    <section className="card-float overflow-hidden">
      <header className="flex items-center gap-2.5 px-6 pb-1 pt-4">
        <span className="text-[10px] font-medium uppercase tracking-[0.2em] text-muted-foreground/75">词稿</span>
        {!editing && labeled > 0 && <span className="num text-[10px] text-muted-foreground/50">{labeled} 段结构</span>}
        {!editing && labeled === 0 && lineCount > 0 && (
          <span className="text-[10px] text-muted-foreground/55">旧词稿 · 还没有段落标签，改一版就会带上</span>
        )}
        <div className="ml-auto flex items-center gap-1">
          {!editing ? (
            <>
              <button
                onClick={copy}
                title="复制歌词"
                className="flex h-7 w-7 items-center justify-center text-muted-foreground transition-colors hover:bg-secondary/70 hover:text-accent"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-accent" /> : <Copy className="h-3.5 w-3.5" />}
              </button>
              <button
                onClick={() => {
                  setDraft(text)
                  setNote('')
                  setEditing(true)
                }}
                title="改词"
                className="flex h-7 w-7 items-center justify-center text-muted-foreground transition-colors hover:bg-secondary/70 hover:text-accent"
              >
                <PenLine className="h-3.5 w-3.5" />
              </button>
            </>
          ) : null}
        </div>
      </header>

      {editing ? (
        <div className="px-6 pb-5 pt-2">
          <textarea
            value={draft}
            spellCheck={false}
            onChange={(event) => setDraft(event.target.value)}
            className="min-h-[300px] w-full resize-y select-text bg-[hsl(var(--surface-2))] px-4 py-3 text-[13.5px] leading-[1.95] tracking-[0.01em] text-foreground/90 outline-none"
          />
          <p className="mt-2 text-[10px] leading-relaxed text-muted-foreground/70">
            段落标签独占一行：[Verse 1] / [Chorus] / [Bridge]… 保存后旧时间轴会作废。
          </p>
          <div className="mt-3 flex items-center gap-2">
            <Button variant="accent" size="sm" onClick={save} disabled={saving || !draft.trim()}>
              {saving ? '保存中…' : '保存词稿'}
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setEditing(false)
                setDraft(text)
                setNote('')
              }}
            >
              取消
            </Button>
            {note && <span className="text-[11px] text-magenta">{note}</span>}
          </div>
        </div>
      ) : (
        <div className="px-6 pb-5 pt-2">
          {sections.length === 0 ? (
            <div className="py-7 text-center text-xs leading-relaxed text-muted-foreground/80">
              这首还没有词稿。
              <br />
              跟制作人说说想写什么，它会先写词给你改。
            </div>
          ) : (
            <div className="mx-auto max-w-[540px] space-y-5 py-2">
              {sections.map((section, index) => (
                <div key={`${section.label}-${index}`}>
                  {section.label && (
                    <div className="mb-1.5 flex items-center gap-2">
                      <span className="text-[10px] font-medium uppercase tracking-[0.24em] text-accent/90">
                        {section.label}
                      </span>
                      <span className="h-px flex-1 bg-border/70" />
                    </div>
                  )}
                  {section.lines.map((line, lineIndex) => (
                    <p
                      key={lineIndex}
                      className="whitespace-pre-wrap text-[15px] leading-[2.05] tracking-[0.01em] text-foreground/90"
                    >
                      {line}
                    </p>
                  ))}
                </div>
              ))}
            </div>
          )}
          {sections.length > 0 && (
            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-border/60 pt-3.5">
              <button
                onClick={() => onSend('就按这版词，出整版吧')}
                className="bg-[hsl(var(--volt)/0.14)] px-3 py-1.5 text-[11px] font-medium text-accent transition-colors hover:bg-[hsl(var(--volt)/0.24)]"
              >
                就按这版词出整版
              </button>
              <button
                onClick={() => onSend('重写一版词，保留现在的段落结构')}
                className="bg-secondary/70 px-3 py-1.5 text-[11px] text-foreground/80 transition-colors hover:text-accent"
              >
                让制作人改一版词
              </button>
              <span className="num ml-auto text-[10px] text-muted-foreground/55">{lineCount} 行</span>
            </div>
          )}
        </div>
      )}
    </section>
  )
}

// ── 制作人台：固定钉在输入框上方，永远看得见它在说什么、等你选什么 ──

/** 回执里带的音频附件 → 就地播放卡（小样/整版出来就能直接点开听，不用回头找试听条）。 */
function AttachmentPlayCard({
  path,
  title,
  track,
  player,
  onPlay,
}: {
  path: string
  title: string
  track: NowPlaying | null
  player: PlayerState
  onPlay: (url: string, title: string) => void
}) {
  const url = api.audioUrl(path)
  const active = track?.url === url
  const playing = active && player.playing
  const ratio = active ? Math.max(0, Math.min(1, player.progress || 0)) : 0
  const name = fileName(path)
  const seek = (event: MouseEvent<HTMLDivElement>) => {
    if (!active) return
    const rect = event.currentTarget.getBoundingClientRect()
    if (!rect.width) return
    player.onSeek(Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)))
  }
  return (
    <div className="flex items-center gap-3 bg-[hsl(var(--surface-2))] px-3 py-2.5">
      <button
        onClick={() => (active ? player.onToggle() : onPlay(url, title || name))}
        className="flex h-9 w-9 shrink-0 items-center justify-center bg-accent text-accent-foreground transition-transform hover:scale-[1.04]"
        aria-label={playing ? '暂停' : '播放'}
      >
        {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="ml-0.5 h-3.5 w-3.5" />}
      </button>
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-2">
          <span className="truncate text-[11.5px] font-medium text-foreground/90">{title || name}</span>
          <span className="num shrink-0 text-[10px] tabular-nums text-muted-foreground">
            {active ? `${fmtTime(player.current)} / ${fmtTime(player.duration)}` : '点播放试听'}
          </span>
        </div>
        <div
          onClick={seek}
          className={cn('mt-1.5 h-[3px] w-full bg-secondary', active ? 'cursor-pointer' : 'cursor-default')}
        >
          <div className="h-full bg-accent transition-[width] duration-150 ease-out" style={{ width: `${Math.round(ratio * 100)}%` }} />
        </div>
        <div className="mt-1 truncate text-[10px] text-muted-foreground/55">{name}</div>
      </div>
    </div>
  )
}

function ProducerCard({
  user,
  reply,
  busy,
  songTitle,
  emptyText,
  track,
  player,
  onPlay,
  onOption,
}: {
  user?: MessageRow
  reply?: MessageRow
  busy: boolean
  songTitle: string
  emptyText?: string
  track: NowPlaying | null
  player: PlayerState
  onPlay: (url: string, title: string) => void
  onOption: (option: Option) => void
}) {
  const options = busy ? [] : reply?.options || []
  const hasText = Boolean(reply?.text && reply.text.trim())
  const attachments = busy ? [] : reply?.attachments || []
  const rawQuote = (user?.text || '').trim()
  const quote = rawQuote.length > 90 ? `${rawQuote.slice(0, 90)}…` : rawQuote
  return (
    <section className="card-float px-5 py-3.5">
      <div className="flex items-center gap-2">
        <span className="grad-brand flex h-[18px] w-[18px] shrink-0 items-center justify-center text-primary-foreground">
          <Sparkles className="h-3 w-3" />
        </span>
        <span className="text-[10px] font-medium uppercase tracking-[0.2em] text-muted-foreground/80">制作人</span>
        {reply?.at ? <span className="num text-[10px] text-muted-foreground/45">{clock(reply.at)}</span> : null}
        {busy && (
          <span className="ml-auto flex items-center gap-1.5 text-[11px] text-muted-foreground">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
            正在想…
          </span>
        )}
      </div>

      {quote && (
        <div className="mt-2 line-clamp-1 border-l-2 border-accent/60 pl-3 text-[11.5px] leading-relaxed text-muted-foreground">
          <span className="mr-1.5 text-muted-foreground/55">你说的</span>
          {quote}
        </div>
      )}

      {!busy && hasText && (
        <div
          key={reply?.at || 0}
          className="mt-2 max-h-[126px] overflow-y-auto whitespace-pre-wrap pr-1 text-[13px] leading-[1.85] text-foreground/90"
        >
          {reply!.text}
        </div>
      )}
      {!busy && !hasText && (
        <p className="mt-2 text-[12.5px] leading-relaxed text-muted-foreground">
          {quote
            ? '这句还没收到回复。可以再说一句，或者到「创作记录」里看上次停在哪。'
            : emptyText || '还没开始聊。说说你想要什么歌——给一个画面、一种情绪，或者一句词都行。'}
        </p>
      )}

      {attachments.length > 0 && (
        <div className="mt-2.5 space-y-2">
          {attachments.map((path) => (
            <AttachmentPlayCard
              key={path}
              path={path}
              title={songTitle}
              track={track}
              player={player}
              onPlay={onPlay}
            />
          ))}
        </div>
      )}

      {options.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-2">
          {options.map((option) => (
            <button
              key={option.say || option.label}
              onClick={() => onOption(option)}
              disabled={busy}
              className="lift bg-secondary/75 px-3 py-1.5 text-left text-[11.5px] leading-snug text-foreground/85 transition-colors hover:text-accent disabled:opacity-50"
            >
              {option.label}
            </button>
          ))}
        </div>
      )}
    </section>
  )
}

// ── 空态：引导 ──────────────────────────────────────────────

function EmptyHero({ onSend }: { onSend: (text: string) => void }) {
  return (
    <div className="flex flex-col items-center pb-4 pt-12 text-center">
      <div className="tile flex h-14 w-14 items-center justify-center shadow-soft">
        <Sparkles className="h-6 w-6" />
      </div>
      <h2 className="mt-6 text-2xl font-semibold tracking-wide">
        一句话，<span className="text-gradient">开一首新歌</span>
      </h2>
      <p className="mt-3 max-w-[440px] text-[13px] leading-relaxed text-muted-foreground">
        先聊方向、定情绪和风格，聊顺了再写词、开唱。
        <br />
        制作人会在下面接你的话，每一步都只报真实进度。
      </p>
      <div className="mt-8 grid w-full max-w-[560px] gap-2">
        {IDEAS.map((idea) => (
          <button
            key={idea}
            onClick={() => onSend(idea)}
            className="card-float lift px-4 py-3 text-left text-xs text-foreground/85 transition-colors hover:text-accent"
          >
            {idea}
          </button>
        ))}
      </div>
    </div>
  )
}

// ── 创作记录抽屉（历史对话，时间线而不是气泡） ─────────────

const HISTORY_STATUS: Record<string, string> = {
  done: '完成',
  failed: '失败',
  cancelled: '已中断',
  blocked: '未通过',
  queued: '排队中',
  running: '在跑',
}

function fileName(path: string): string {
  return String(path || '').split(/[\\/]/).pop() || ''
}

function HistoryDrawer({
  project,
  messages,
  busy,
  onOption,
  onClose,
}: {
  project: Project | null
  messages: MessageRow[]
  busy: boolean
  onOption: (option: Option) => void
  onClose: () => void
}) {
  const listRef = useRef<HTMLDivElement>(null)
  const [clearAsk, setClearAsk] = useState(false)
  const clearTimer = useRef<number | null>(null)

  useEffect(() => {
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [])

  useEffect(() => {
    return () => {
      if (clearTimer.current !== null) window.clearTimeout(clearTimer.current)
    }
  }, [])

  const clearChat = async () => {
    if (!project) return
    if (!clearAsk) {
      setClearAsk(true)
      if (clearTimer.current !== null) window.clearTimeout(clearTimer.current)
      clearTimer.current = window.setTimeout(() => setClearAsk(false), 3000)
      return
    }
    if (clearTimer.current !== null) window.clearTimeout(clearTimer.current)
    setClearAsk(false)
    try {
      await api.clearChat(project.id)
      window.dispatchEvent(new Event('af:chat-cleared'))
      onClose()
    } catch {
      // 网络抖一下就当没清，下次再点
    }
  }

  return (
    <div className="absolute inset-0 z-30 flex justify-end">
      <div className="absolute inset-0 bg-background/55" onClick={onClose} />
      <aside className="fold-panel relative flex h-full w-[440px] max-w-[82%] flex-col">
        <header className="flex shrink-0 items-start justify-between gap-3 px-5 pb-3 pt-4">
          <div>
            <div className="text-[10px] font-medium uppercase tracking-[0.2em] text-muted-foreground/70">创作记录</div>
            <div className="mt-0.5 text-sm font-semibold text-foreground/95">这一路是怎么聊过来的</div>
          </div>
          <button
            onClick={onClose}
            aria-label="关闭创作记录"
            className="flex h-7 w-7 items-center justify-center text-muted-foreground transition-colors hover:bg-secondary/70 hover:text-foreground"
          >
            <X className="h-4 w-4" />
          </button>
        </header>

        <div ref={listRef} className="min-h-0 flex-1 select-text overflow-y-auto px-5 pb-4">
          {messages.length === 0 ? (
            <div className="py-10 text-center text-xs text-muted-foreground">还没有记录。发第一句想法，这里就会开始记。</div>
          ) : (
            <ol className="space-y-4 border-l border-border/80 pl-4">
              {messages.map((message, index) => {
                const mine = message.role === 'user'
                const status = HISTORY_STATUS[message.status || '']
                return (
                  <li key={`${message.at}-${index}`} className="relative">
                    <span
                      className={cn(
                        'absolute -left-[20.5px] top-[5px] h-[5px] w-[5px] rounded-full',
                        mine ? 'bg-accent' : 'bg-muted-foreground/55',
                      )}
                    />
                    <div className="flex items-baseline gap-2">
                      <span
                        className={cn(
                          'text-[10px] font-medium uppercase tracking-[0.16em]',
                          mine ? 'text-accent' : 'text-foreground/75',
                        )}
                      >
                        {mine ? '你' : '制作人'}
                      </span>
                      <span className="num text-[10px] text-muted-foreground/45">{clock(message.at)}</span>
                      {status && (
                        <span
                          className={cn(
                            'text-[10px]',
                            message.status === 'failed' || message.status === 'blocked'
                              ? 'text-magenta'
                              : 'text-muted-foreground/60',
                          )}
                        >
                          {status}
                        </span>
                      )}
                    </div>
                    {message.text && (
                      <p className="mt-1 whitespace-pre-wrap break-words text-[12px] leading-relaxed text-foreground/85">
                        {message.text}
                      </p>
                    )}
                    {message.lyrics && (
                      <div className="mt-1.5 max-h-[190px] overflow-y-auto whitespace-pre-wrap bg-[hsl(var(--surface-2))] px-3 py-2 text-[11px] leading-[1.9] text-foreground/70">
                        {message.lyrics}
                      </div>
                    )}
                    {message.options && message.options.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {message.options.map((option) => (
                          <button
                            key={option.say || option.label}
                            disabled={busy}
                            onClick={() => {
                              onOption(option)
                              onClose()
                            }}
                            className="bg-secondary/65 px-2.5 py-1 text-left text-[10.5px] text-foreground/75 transition-colors hover:text-accent disabled:opacity-40"
                          >
                            {option.label}
                          </button>
                        ))}
                      </div>
                    )}
                    {message.attachments && message.attachments.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {message.attachments.map((path) => (
                          <span key={path} className="max-w-[220px] truncate bg-secondary/60 px-2 py-0.5 text-[10px] text-foreground/70">
                            {fileName(path)}
                          </span>
                        ))}
                      </div>
                    )}
                    {(message.thoughts?.length || message.trace?.length) ? (
                      <details className="mt-1.5 text-[10.5px] text-muted-foreground/70">
                        <summary className="cursor-pointer select-none hover:text-accent">
                          思考与调用 · {(message.thoughts?.length || 0) + (message.trace?.length || 0)} 步
                        </summary>
                        <div className="mt-1.5 space-y-1 border-l border-border/60 pl-2.5 leading-relaxed">
                          {(message.thoughts || []).map((thought, i) => (
                            <div key={`t${i}`} className="whitespace-pre-wrap">{thought}</div>
                          ))}
                          {(message.trace || []).map((step, i) => (
                            <div key={`s${i}`} className="whitespace-pre-wrap break-all">
                              <span className="text-accent/80">{step.tool}</span>
                              {step.args && Object.keys(step.args).length > 0
                                ? ` ${JSON.stringify(step.args).slice(0, 160)}`
                                : ''}
                            </div>
                          ))}
                        </div>
                      </details>
                    ) : null}
                  </li>
                )
              })}
            </ol>
          )}
        </div>

        {project && messages.length > 0 && (
          <footer className="flex shrink-0 items-center justify-between px-5 py-3">
            <span className="text-[10px] text-muted-foreground/50">清空只删记录，作品和曲库文件都不动</span>
            <button
              onClick={clearChat}
              className={cn(
                'text-[10px] uppercase tracking-[0.14em] transition-colors',
                clearAsk ? 'text-magenta' : 'text-muted-foreground/50 hover:text-magenta/80',
              )}
            >
              {clearAsk ? '再点一次确认清空' : '清空记录'}
            </button>
          </footer>
        )}
      </aside>
    </div>
  )
}

// ── 组装 ────────────────────────────────────────────────────

interface Props {
  project: Project | null
  messages: MessageRow[]
  snapshot: QueueSnapshot | null
  busy: boolean
  activeSongId: string
  onPickSong: (sid: string) => void
  onSend: (text: string) => void
  onOption: (option: Option) => void
  onPlay: (url: string, title: string) => void
  onCancelJob: (job: JobRow) => void
  onRetryJob: (job: JobRow) => void
  track: NowPlaying | null
  player: PlayerState
  /** 别的页面点工具带回来的那句话：只预填，不替人发。 */
  prefill?: string
  onPrefillUsed?: () => void
  onNavigate: (view: NavId) => void
  onRefresh: () => void
}

export function Workbench({
  project,
  messages,
  snapshot,
  busy,
  activeSongId,
  onPickSong,
  onSend,
  onOption,
  onPlay,
  onCancelJob,
  onRetryJob,
  track,
  player,
  prefill,
  onPrefillUsed,
  onNavigate,
  onRefresh,
}: Props) {
  const songs = project?.songs || []
  const song =
    songs.find((item) => item.id === activeSongId)
    || songs.find((item) => item.id === project?.focus_song)
    || songs[0]
    || null
  const runningSongId = snapshot?.running?.song_id || snapshot?.queue?.[0]?.song_id || ''
  const runningJob = snapshot?.running || null
  const stoppingJob = Boolean(runningJob?.cancel_requested)
  // 制作人卡只讲当前这首：切到别的歌，不能把另一首的回执和试听卡带过来。
  // 正在想的时候还没有回复，引用的是刚发出去的那句。
  const exchange = useMemo(() => {
    if (busy) return { user: lastUserMessage(messages), reply: undefined }
    if (song?.id) return exchangeForSong(messages, song.id)
    return latestExchange(messages)
  }, [busy, messages, song?.id])
  const { user, reply } = exchange

  const [draft, setDraft] = useState('')
  const [historyOpen, setHistoryOpen] = useState(false)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)

  // 从后期页点「调音/tune」回来：把那句话填进输入框，光标落位，人改两个字就能发。
  useEffect(() => {
    if (!prefill) return
    setDraft((prev) => (prev.trim() ? prev : prefill))
    const node = inputRef.current
    if (node) {
      node.focus()
      window.requestAnimationFrame(() => node.setSelectionRange(node.value.length, node.value.length))
    }
    onPrefillUsed?.()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefill])

  // 换歌：舞台从作品开头看起（词稿第一段），不是每次都被拽到尾巴。
  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = 0
  }, [song?.id])

  // 换工程时收起抽屉，避免串着看上一个工程的历史。
  useEffect(() => {
    setHistoryOpen(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project?.id])

  const send = () => {
    const text = draft.trim()
    if (!text || busy) return
    setDraft('')
    onSend(text)
  }

  const chips: string[] = []
  if (song?.style) chips.push(song.style.length > 30 ? `${song.style.slice(0, 30)}…` : song.style)
  if (song?.bpm) chips.push(`${song.bpm} BPM`)
  if (song?.target_voice) chips.push(song.target_voice)
  if (song?.duration) chips.push(fmtTime(Number(song.duration)))
  const showHero = !song && messages.length === 0

  return (
    <div className="flex h-full min-h-0">
      <SongRail
        project={project}
        activeId={song?.id || ''}
        runningSongId={runningSongId}
        onPick={onPickSong}
        onNavigate={onNavigate}
      />

      <section className="relative flex min-w-0 flex-1 flex-col">
        <header className="shrink-0 px-8 pb-3 pt-5">
          <div className="mx-auto flex w-full max-w-[680px] items-start justify-between gap-4">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2 text-[10px] font-medium uppercase tracking-[0.2em] text-muted-foreground/70">
                <span>当前作品</span>
                <span className="h-px w-5 bg-border" />
                <span className="num">{song ? (song.versions ? `${song.versions} 个渲染版本` : '还没出过成品') : '—'}</span>
              </div>
              <h1 className="mt-1.5 truncate text-[24px] font-semibold leading-tight tracking-wide text-foreground">
                {song?.title || '还没定下作品'}
              </h1>
              {chips.length > 0 && (
                <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                  {chips.map((chip) => (
                    <span
                      key={chip}
                      title={chip === chips[0] ? song?.style : undefined}
                      className="max-w-[300px] truncate bg-secondary/60 px-2 py-0.5 text-[10.5px] text-foreground/70"
                    >
                      {chip}
                    </span>
                  ))}
                </div>
              )}
            </div>
            <button
              onClick={() => setHistoryOpen(true)}
              className="mt-1 flex shrink-0 items-center gap-1.5 bg-secondary/60 px-3 py-2 text-[11px] text-foreground/80 transition-colors hover:bg-secondary hover:text-accent"
            >
              <History className="h-3.5 w-3.5" />
              创作记录
              {messages.length > 0 && <span className="num text-[10px] text-muted-foreground/70">{messages.length}</span>}
            </button>
          </div>
        </header>

        <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto px-8">
          <div className="mx-auto flex w-full max-w-[680px] flex-col gap-4 pb-6 pt-1">
            {showHero ? (
              <EmptyHero onSend={onSend} />
            ) : (
              <>
                {song && (song.audio || song.render) && (
                  <ListenBar song={song} track={track} player={player} onPlay={onPlay} />
                )}
                {song && song.nodes?.review === 'blocked' && <ReviewNotice song={song} />}
                {song && song.lyrics ? (
                  <LyricsStage song={song} onSend={onSend} onRefresh={onRefresh} />
                ) : song ? (
                  <section className="card-float px-6 py-9 text-center">
                    <div className="text-[13px] text-foreground/85">《{song.title}》还没有词稿</div>
                    <p className="mt-1.5 text-[11.5px] leading-relaxed text-muted-foreground/80">
                      跟制作人说想写什么，它会先出词给你改；词定了再开唱。
                    </p>
                  </section>
                ) : (
                  <section className="card-float px-6 py-9 text-center">
                    <div className="text-[13px] text-foreground/85">还没有作品</div>
                    <p className="mt-1.5 text-[11.5px] leading-relaxed text-muted-foreground/80">
                      聊定方向后，制作人会开一首新歌，歌名和词稿会出现在这里。
                    </p>
                  </section>
                )}
              </>
            )}
          </div>
        </div>

        <footer className="shrink-0 px-8 pb-5 pt-2">
          <div className="mx-auto w-full max-w-[680px] space-y-2">
            {!showHero && (
              <ProducerCard
                user={user}
                reply={reply}
                busy={busy}
                songTitle={songs.find((item) => item.id === reply?.song_id)?.title || ''}
                emptyText={
                  song
                    ? `《${song.title}》还没在这里聊过。直接说要改哪儿，或者说「出整版」。`
                    : undefined
                }
                track={track}
                player={player}
                onPlay={onPlay}
                onOption={onOption}
              />
            )}
            <div className="card-float flex items-end gap-2 p-2">
              <Textarea
                ref={inputRef}
                value={draft}
                placeholder={song ? `接着《${song.title}》聊，或者说「再写一首…」开新歌…` : '想做什么样的歌？先说个大概方向…'}
                className="min-h-[42px] max-h-32 resize-none border-0 bg-transparent px-2 py-1.5 shadow-none focus-visible:ring-0"
                rows={2}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault()
                    send()
                  }
                }}
              />
              {busy ? (
                <Button
                  variant="outline"
                  size="icon"
                  className="h-9 w-9 shrink-0"
                  disabled
                  title="制作人正在回复…"
                >
                  <Loader2 className="h-4 w-4 animate-spin" />
                </Button>
              ) : (
                <>
                  {runningJob && (
                    <Button
                      variant="outline"
                      size="icon"
                      className={cn(
                        'h-9 w-9 shrink-0',
                        stoppingJob && 'border-magenta/50 text-magenta',
                      )}
                      onClick={() => onCancelJob(runningJob)}
                      disabled={stoppingJob}
                      title={stoppingJob ? '正在中断：等引擎子进程停下' : '中断正在跑的任务（没跑完的步骤作废，之前出的版本不受影响）'}
                    >
                      <Square className="h-3.5 w-3.5" fill="currentColor" />
                    </Button>
                  )}
                  <Button
                    variant="accent"
                    size="icon"
                    className="bg-accent h-9 w-9 shrink-0 text-accent-foreground"
                    onClick={send}
                    disabled={!draft.trim()}
                  >
                    <SendHorizonal className="h-4 w-4" />
                  </Button>
                </>
              )}
            </div>
            <div className="mt-1.5 flex items-center gap-1.5 px-1 text-[10px] text-muted-foreground/55">
              <span className="h-1 w-1 shrink-0 rounded-full bg-accent/70" />
              {song ? (
                <span className="truncate">正在对着《{song.title}》说 · 想开新歌直接说「再写一首…」</span>
              ) : (
                <span>Enter 发送 · Shift+Enter 换行</span>
              )}
              <span className="ml-auto shrink-0">实时进度看右侧工作台</span>
            </div>
          </div>
        </footer>

        {historyOpen && (
          <HistoryDrawer
            project={project}
            messages={messages}
            busy={busy}
            onOption={onOption}
            onClose={() => setHistoryOpen(false)}
          />
        )}
      </section>

      <StudioPanel project={project} snapshot={snapshot} onCancel={onCancelJob} onRetry={onRetryJob} />
    </div>
  )
}