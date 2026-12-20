import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, FolderKanban, HardDrive, Loader2, Moon, Palette, PlugZap, ShieldCheck, Sun, Trash2 } from 'lucide-react'
import type { ChatSettings, Project } from '@/lib/types'
import * as api from '@/lib/api'
import { ACCENTS, applyTheme, readAccent, readTheme, type AccentId, type ThemeMode } from '@/lib/theme'
import { enterUp } from '@/lib/anim'
import { cn } from '@/lib/cn'

/** 设置全屏页：外观（亮暗/主色调）· 大模型 · 工程管理 · 数据清理。 */
export function SettingsView() {
  const [theme, setTheme] = useState<ThemeMode>(readTheme)
  const [accent, setAccent] = useState<AccentId>(readAccent)
  const [settings, setSettings] = useState<ChatSettings | null>(null)
  const [apiKey, setApiKey] = useState('')
  const [busy, setBusy] = useState<'save' | 'test' | ''>('')
  const [note, setNote] = useState('')
  const [projects, setProjects] = useState<Project[]>([])
  const [projectNote, setProjectNote] = useState('')
  const [confirming, setConfirming] = useState('')
  const confirmTimer = useRef<number | null>(null)
  const [usage, setUsage] = useState<api.UsageReport | null>(null)
  const [libIds, setLibIds] = useState<Set<string>>(new Set())
  const [dataNote, setDataNote] = useState('')
  const [pruning, setPruning] = useState(false)
  const [pruneAsk, setPruneAsk] = useState(false)
  const [trashAsk, setTrashAsk] = useState(false)
  const [emptying, setEmptying] = useState(false)
  const trashTimer = useRef<number | null>(null)
  const pruneTimer = useRef<number | null>(null)

  const refreshUsage = () => api.studioUsage().then(setUsage).catch(() => {})

  const refreshLibraryIds = () => {
    api.studioTracks(true)
      .then((data) => setLibIds(new Set(data.tracks.map((track) => String(track.project_id || '')))))
      .catch(() => {})
  }

  const refresh = () => api.settings().then(setSettings).catch(() => {})
  const refreshProjects = () => {
    api.projects().then((data) => setProjects(data.projects)).catch(() => {})
  }
  useEffect(() => {
    refresh()
    refreshUsage()
    refreshProjects()
    refreshLibraryIds()
    enterUp(document.getElementById('settings-root'))
    return () => {
      if (confirmTimer.current !== null) window.clearTimeout(confirmTimer.current)
      if (pruneTimer.current !== null) window.clearTimeout(pruneTimer.current)
      if (trashTimer.current !== null) window.clearTimeout(trashTimer.current)
    }
  }, [])

  const pickTheme = (mode: ThemeMode) => {
    setTheme(mode)
    applyTheme(mode, accent)
  }

  const pickAccent = (id: AccentId) => {
    setAccent(id)
    applyTheme(theme, id)
  }

  const saveKey = async () => {
    if (!apiKey.trim()) return
    setBusy('save')
    setNote('')
    try {
      await api.setApiKey(apiKey.trim())
      setApiKey('')
      setNote('密钥已写进 .env，立即生效。')
      refresh()
    } catch (error) {
      setNote(`保存失败：${(error as Error).message}`)
    } finally {
      setBusy('')
    }
  }

  const testKey = async () => {
    setBusy('test')
    setNote('')
    try {
      const result = await api.testChat()
      setNote(result.ok ? `连接正常（${result.latency_ms ?? '?'}ms）` : `连不上：${result.detail ?? ''}`)
    } catch (error) {
      setNote(`测试失败：${(error as Error).message}`)
    } finally {
      setBusy('')
    }
  }

  const chat = settings?.chat
  const trashMb = usage?.buckets.find((bucket) => bucket.key === 'trash')?.mb ?? 0

  return (
    <div id="settings-root" className="mx-auto grid w-full max-w-[1180px] grid-flow-row-dense grid-cols-2 gap-x-5 gap-y-6 px-6 pb-10 pt-2">
      {/* 外观 */}
      <section className="card-float col-span-2 p-4">
        <div className="mb-3 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          <Palette className="h-3 w-3" />
          外观
        </div>
        <div className="flex flex-wrap items-center gap-6">
          <div>
            <div className="mb-2 text-[11px] text-muted-foreground">亮暗主题</div>
            <div className="flex gap-2">
              <button
                className={cn(
                  'card-float flex items-center gap-2 px-4 py-2.5 text-xs transition-colors',
                  theme === 'dark' && 'tint text-accent',
                )}
                onClick={() => pickTheme('dark')}
              >
                <Moon className="h-3.5 w-3.5" />
                暗色
              </button>
              <button
                className={cn(
                  'card-float flex items-center gap-2 px-4 py-2.5 text-xs transition-colors',
                  theme === 'light' && 'tint text-accent',
                )}
                onClick={() => pickTheme('light')}
              >
                <Sun className="h-3.5 w-3.5" />
                亮色
              </button>
            </div>
          </div>
          <div>
            <div className="mb-2 text-[11px] text-muted-foreground">主色调</div>
            <div className="flex gap-2">
              {ACCENTS.map((item) => (
                <button
                  key={item.id}
                  className={cn(
                    'relative h-7 w-7 transition-transform hover:scale-105',
                    "after:content-[''] after:absolute after:-bottom-2.5 after:left-0 after:h-[2px] after:w-full after:bg-transparent after:transition-colors",
                    accent === item.id && 'after:bg-accent',
                  )}
                  style={{ background: item.swatch }}
                  onClick={() => pickAccent(item.id)}
                  title={item.label}
                  aria-label={`主色调 ${item.label}`}
                />
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* 大模型 */}
      <section className="card-float p-4">
        <div className="mb-3 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          <PlugZap className="h-3 w-3" />
          大模型
          {chat?.configured ? (
            <span className="flex items-center gap-1 text-accent">
              <ShieldCheck className="h-3 w-3" />
              已配置
            </span>
          ) : (
            <span className="text-destructive">未配置</span>
          )}
        </div>
        <div className="grid grid-cols-2 gap-x-3 gap-y-2 text-xs">
          <div>
            <div className="text-muted-foreground">模型</div>
            <div className="mt-0.5 font-medium">{chat?.model ?? '—'}</div>
          </div>
          <div>
            <div className="text-muted-foreground">接口地址</div>
            <div className="mt-0.5 truncate font-medium">{chat?.base_url ?? '—'}</div>
          </div>
          <div>
            <div className="text-muted-foreground">密钥</div>
            <div className="mt-0.5 font-medium">{chat?.key_hint ?? '未设置'}</div>
          </div>
          <div>
            <div className="text-muted-foreground">配置文件</div>
            <div className="mt-0.5 truncate font-medium" title={settings?.env_file}>
              {settings?.env_file_exists ? settings?.env_file : '尚未创建'}
            </div>
          </div>
        </div>
        <div className="mt-3 flex items-end gap-2">
          <div className="min-w-0 flex-1">
            <div className="mb-1 text-[11px] text-muted-foreground">更新 API Key</div>
            <input
              type="password"
              placeholder="sk-…"
              value={apiKey}
              onChange={(event) => setApiKey(event.target.value)}
              className="h-8 w-full bg-secondary/50 px-2 text-xs transition-colors focus:outline-none focus:ring-1 focus:ring-ring"
            />
          </div>
          <button
            className="bg-accent flex shrink-0 items-center gap-1 px-3 py-1.5 text-xs font-medium text-accent-foreground disabled:opacity-50"
            onClick={saveKey}
            disabled={!apiKey.trim() || busy !== ''}
          >
            {busy === 'save' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            保存
          </button>
          <button
            className="flex shrink-0 items-center gap-1 bg-secondary/70 px-3 py-1.5 text-xs transition-colors hover:bg-secondary hover:text-accent disabled:opacity-50"
            onClick={testKey}
            disabled={busy !== ''}
          >
            {busy === 'test' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <PlugZap className="h-3.5 w-3.5" />}
            测试连接
          </button>
        </div>
        {note && (
          <div className="mt-2 flex items-center gap-1.5 text-[11px] text-accent">
            <CheckCircle2 className="h-3 w-3" />
            {note}
          </div>
        )}
      </section>

      {/* 工程管理：只清退不切换。探针/废弃工程在这删掉，聊天永远用最新工程。 */}
      <section className="card-float col-span-2 p-4">
        <div className="mb-3 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          <FolderKanban className="h-3 w-3" />
          工程管理
          <span className="ml-auto normal-case tracking-normal text-[10px] text-muted-foreground/60">删除不可恢复</span>
        </div>
        {projects.length === 0 && (
          <div className="py-4 text-center text-[11px] text-muted-foreground/70">还没有工程。</div>
        )}
        <div className="grid grid-cols-2 gap-1.5">
          {projects.map((project) => (
            <div key={project.id} className="flex items-center gap-2 bg-secondary/40 px-2.5 py-2">
              <div className="min-w-0 flex-1">
                <div className="truncate text-xs text-foreground/90">{project.title}</div>
                <div className="truncate text-[10px] text-muted-foreground">
                  {project.song_count ?? project.songs?.length ?? 0} 首歌
                </div>
              </div>
              <button
                className={cn(
                  'flex shrink-0 items-center gap-1 px-2 py-1 text-[10px] transition-colors',
                  confirming === project.id
                    ? 'bg-magenta/15 text-magenta'
                    : 'bg-secondary/70 text-muted-foreground hover:bg-secondary hover:text-destructive',
                )}
                onClick={async () => {
                  if (confirming !== project.id) {
                    setConfirming(project.id)
                    if (confirmTimer.current !== null) window.clearTimeout(confirmTimer.current)
                    confirmTimer.current = window.setTimeout(() => setConfirming(''), 3000)
                    return
                  }
                  if (confirmTimer.current !== null) window.clearTimeout(confirmTimer.current)
                  setConfirming('')
                  try {
                    await api.deleteProject(project.id)
                    setProjectNote(`已删除「${project.title}」`)
                    refreshProjects()
                  } catch (error) {
                    setProjectNote(`删除失败：${(error as Error).message}`)
                  }
                }}
              >
                <Trash2 className="h-3 w-3" />
                {confirming === project.id ? '确认删除' : '删除'}
              </button>
            </div>
          ))}
        </div>
        {projectNote && <div className="mt-2 text-[11px] text-accent">{projectNote}</div>}
      </section>

      {/* 数据：先看占多少，再决定清什么。清理都不删已入库的歌。 */}
      <section className="card-float col-span-2 p-4">
        <div className="mb-3 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          <HardDrive className="h-3 w-3" />
          数据
          <span className="ml-auto normal-case tracking-normal text-[10px] text-muted-foreground/60">清理前自动备份</span>
        </div>
        {usage ? (
          <>
            <div className="mb-1.5 text-sm font-semibold text-foreground/90">
              {(usage.total_mb / 1024).toFixed(2)} <span className="text-[11px] font-normal text-muted-foreground">GB</span>
              <span className="ml-2 text-[10px] font-normal text-muted-foreground/60">全部工程，含未入库草稿</span>
            </div>
            <div className="mb-3 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
              {usage.buckets.filter((bucket) => bucket.mb > 0).map((bucket) => (
                <span key={bucket.key}>{bucket.label} {bucket.mb >= 1024 ? `${(bucket.mb / 1024).toFixed(1)} GB` : `${bucket.mb} MB`}</span>
              ))}
            </div>
            <div className="mb-3 space-y-1">
              {usage.songs
                .filter((song) => song.mb > 0)
                .sort((a, b) => Number(libIds.has(b.song_id)) - Number(libIds.has(a.song_id)) || b.mb - a.mb)
                .map((song) => (
                  <div key={song.song_id} className="flex items-center gap-2 bg-secondary/40 px-2.5 py-1.5 text-[11px]">
                    <span className="min-w-0 flex-1 truncate text-foreground/85">{song.title}</span>
                    <span className={cn('shrink-0 text-[10px]', libIds.has(song.song_id) ? 'text-accent' : 'text-muted-foreground/50')}>
                      {libIds.has(song.song_id) ? '已入库' : '草稿'}
                    </span>
                    <span className="shrink-0 text-muted-foreground">{song.renders} 版</span>
                    <span className="w-16 shrink-0 text-right tabular-nums text-muted-foreground">{song.mb} MB</span>
                  </div>
                ))}
            </div>
            <div className="mb-2 text-[10px] text-muted-foreground/50">
              {usage.songs.length
                ? `这是磁盘占用，不是曲库：带「已入库」的是曲库成品，其余是工程里的稿；曲库共 ${libIds.size} 首`
                : `作品目录是空的；曲库里的 ${libIds.size} 首存在 data/library，不在这个列表里`}
            </div>
            {!!usage.orphan_count && (
              <div className="mb-2 text-[10px] text-magenta/80">
                另有 {usage.orphan_count} 个工程已删、文件还留在盘上的残稿（{usage.orphan_mb} MB），点「清理旧版本」一起收进回收站
              </div>
            )}
          </>
        ) : (
          <div className="py-3 text-center text-[11px] text-muted-foreground/60">正在算占用…</div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <button
            className={cn(
              'flex items-center gap-1.5 px-3 py-1.5 text-[11px] transition-colors',
              pruneAsk ? 'bg-magenta/15 text-magenta' : 'bg-secondary/70 text-foreground/85 hover:bg-secondary',
            )}
            disabled={pruning}
            onClick={async () => {
              if (!pruneAsk) {
                setPruneAsk(true)
                if (pruneTimer.current !== null) window.clearTimeout(pruneTimer.current)
                pruneTimer.current = window.setTimeout(() => setPruneAsk(false), 3000)
                return
              }
              if (pruneTimer.current !== null) window.clearTimeout(pruneTimer.current)
              setPruneAsk(false)
              setPruning(true)
              try {
                const res = await api.studioPrune(2)
                const parts: string[] = []
                if (res.moved) parts.push(`${res.moved} 个旧版本`)
                if (res.orphan_moved) parts.push(`${res.orphan_moved} 个已删工程的残稿（${res.orphan_mb} MB）`)
                setDataNote(parts.length
                  ? `已移进回收站：${parts.join('、')}；确认没问题后可清空 data/trash 释放空间`
                  : '没有可清理的旧版本')
                refreshUsage()
              } catch (error) {
                setDataNote(`清理失败：${(error as Error).message}`)
              } finally {
                setPruning(false)
              }
            }}
          >
            {pruning ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
            {pruneAsk ? '确认移入回收站？' : '清理旧版本（每首留 2 版）'}
          </button>
          {trashMb > 0 && (
            <button
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 text-[11px] transition-colors',
                trashAsk ? 'bg-magenta/20 text-magenta' : 'bg-secondary/70 text-foreground/85 hover:bg-secondary',
              )}
              disabled={emptying}
              onClick={async () => {
                if (!trashAsk) {
                  setTrashAsk(true)
                  if (trashTimer.current !== null) window.clearTimeout(trashTimer.current)
                  trashTimer.current = window.setTimeout(() => setTrashAsk(false), 3000)
                  return
                }
                if (trashTimer.current !== null) window.clearTimeout(trashTimer.current)
                setTrashAsk(false)
                setEmptying(true)
                try {
                  const res = await api.emptyTrash()
                  setDataNote(`回收站已清空，释放 ${res.freed_mb} MB`)
                  refreshUsage()
                  refreshLibraryIds()
                } catch (error) {
                  setDataNote(`清空失败：${(error as Error).message}`)
                } finally {
                  setEmptying(false)
                }
              }}
            >
              {emptying ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
              {trashAsk
                ? `确认永久删除 ${trashMb >= 1024 ? `${(trashMb / 1024).toFixed(2)} GB` : `${trashMb} MB`}？`
                : `清空回收站（${trashMb >= 1024 ? `${(trashMb / 1024).toFixed(2)} GB` : `${trashMb} MB`}）`}
            </button>
          )}
        </div>
        {dataNote && <div className="mt-2 text-[11px] text-accent">{dataNote}</div>}
      </section>

      {/* 运行环境 */}
      <section className="card-float col-span-1 self-start p-4">
        <div className="mb-2 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          运行环境
        </div>
        <div className="flex flex-wrap gap-x-8 gap-y-1 text-xs">
          <span className="flex gap-1.5">
            <span className="text-muted-foreground">数据目录</span>
            <span className="max-w-[360px] truncate" title={settings?.data_dir}>
              {settings?.data_dir}
            </span>
          </span>
          <span className="flex gap-1.5">
            <span className="text-muted-foreground">渲染引擎</span>
            <span>ACE-Step 1.5（本机 XPU）</span>
          </span>
        </div>
      </section>
    </div>
  )
}
