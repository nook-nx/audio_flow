import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { ChatPayload, EventMsg, JobRow, MessageRow, Option, Project, QueueSnapshot } from '@/lib/types'
import * as api from '@/lib/api'
import { TitleBar } from '@/components/TitleBar'
import { Workbench } from '@/components/Workbench'
import { WorksView } from '@/components/WorksView'
import { SettingsView } from '@/components/SettingsView'
import type { NowPlaying } from '@/lib/types'
import { FullPage } from '@/components/FullPage'
import { PostView } from '@/components/PostView'
import { TooltipProvider } from '@/components/ui/tooltip'
import { desktop } from '@/lib/desktop'
import { claimAudio } from '@/lib/audioBus'
import { VoiceView } from '@/components/VoiceView'

type ViewId = 'chat' | 'works' | 'post' | 'voice' | 'settings'

export default function App() {
  const [view, setView] = useState<ViewId>('chat')
  const [projects, setProjects] = useState<Project[]>([])
  const [projectId, setProjectId] = useState('')
  const [backendUp, setBackendUp] = useState(true)
  const [messages, setMessages] = useState<MessageRow[]>([])
  const [queue, setQueue] = useState<QueueSnapshot | null>(null)
  const [busy, setBusy] = useState(false)
  /** 主舞台当前展示的歌：点左栏切，或跟着后端 focus_song 走（新歌一建出来焦点就跳过去）。 */
  const [songPick, setSongPick] = useState('')
  const focusSeenRef = useRef('')
  // ── 全局播放器：单个 audio 单例，队列 + 当前曲 + 进度 ──────
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const [playlist, setPlaylist] = useState<NowPlaying[]>([])
  const [playIndex, setPlayIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [playProgress, setPlayProgress] = useState(0)
  const [playCurrent, setPlayCurrent] = useState(0)
  const [playDuration, setPlayDuration] = useState(0)
  /** 别的页面点工具带回来的那句话：回制作台时预填进输入框。 */
  const [prefill, setPrefill] = useState('')
  const busyRef = useRef(false)

  const track = playlist[playIndex] ?? null

  const currentProject = useMemo(
    () => projects.find((item) => item.id === projectId) || projects[0] || null,
    [projects, projectId],
  )

  // 主舞台当前作品：手点的优先（必须还在这个工程里），否则跟 focus_song / current_song / 第一首。
  const activeSongId = useMemo(() => {
    const songs = currentProject?.songs || []
    if (songPick && songs.some((item) => item.id === songPick)) return songPick
    return currentProject?.focus_song || currentProject?.current_song || songs[0]?.id || ''
  }, [currentProject, songPick])

  // 后端焦点变了（新建歌、排了新活、另开了歌）：舞台跟着跳过去。
  useEffect(() => {
    const focus = currentProject?.focus_song || ''
    if (focus && focus !== focusSeenRef.current) {
      focusSeenRef.current = focus
      setSongPick(focus)
    }
  }, [currentProject?.focus_song])

  const pickSong = useCallback(
    async (sid: string) => {
      if (!currentProject || !sid) return
      setSongPick(sid)
      focusSeenRef.current = sid
      try {
        await api.setFocus(currentProject.id, sid)
      } catch {
        /* 焦点没写上也不影响看词/播歌，下一句仍按当前选择发 */
      }
    },
    [currentProject],
  )

  // ── 数据装载 ─────────────────────────────────────────────
  // 默认进"正在用的工程"，而不是列表第一个：后端按 title 把探针/未命名工程压到最后，
  // 但排序一改客户端也要有兜底，免得好端端的对话又记进探针工程。
  const isProbe = (title: string) => /探针|未命名|test|probe|回归/i.test(title || '')

  const refreshProjects = useCallback(async () => {
    try {
      const { projects: rows } = await api.projects()
      setProjects(rows)
      setProjectId((prev) => {
        if (prev && rows.some((item) => item.id === prev)) return prev
        return (rows.find((item) => !isProbe(item.title)) || rows[0])?.id || ''
      })
    } catch {
      // 后端还没起来时静默；轮询会再试
    }
  }, [])

  const refreshQueue = useCallback(async () => {
    try {
      setQueue(await api.jobs())
    } catch {
      // 同上
    }
  }, [])

  const refreshMessages = useCallback(async (pid: string) => {
    if (!pid) {
      setMessages([])
      return
    }
    try {
      const { messages: rows } = await api.messages(pid)
      setMessages(rows)
    } catch {
      setMessages([])
    }
  }, [])

  useEffect(() => {
    refreshProjects()
    refreshQueue()
    // 队列很便宜，5 秒兜一次；工程列表要扫全盘（几千个文件），
    // 主要靠 SSE 推，兜底拉长到 30 秒——两个都跑 5 秒等于每 5 秒扫一次盘。
    const fast = window.setInterval(refreshQueue, 5000)
    const slow = window.setInterval(refreshProjects, 30000)
    return () => {
      window.clearInterval(fast)
      window.clearInterval(slow)
    }
  }, [refreshProjects, refreshQueue])

  useEffect(() => {
    refreshMessages(projectId)
  }, [projectId, refreshMessages])

  // 设置页清完聊天：当前会话立刻按新记录重拉，不用手点刷新。
  useEffect(() => {
    const reload = () => refreshMessages(projectId)
    window.addEventListener('af:chat-cleared', reload)
    return () => window.removeEventListener('af:chat-cleared', reload)
  }, [projectId, refreshMessages])

  // ── SSE 实况：job/歌/工程一变就刷 ─────────────────────────
  useEffect(() => {
    const stop = api.listenEvents((event: EventMsg) => {
      const type = String(event.type)
      if (type.startsWith('job.')) refreshQueue()
      // 任务有结果、新消息进对话，都要把对话刷出来——不然写词跑完了用户看不见
      if (type === 'chat.appended' || type === 'job.done' || type === 'job.failed' || type === 'job.cancelled') {
        refreshMessages(projectId)
      }
      // 任务收工可能改了 brief/词稿/渲染/母带：工程行也刷一次，主舞台才看得到新词和新成品。
      // 被中断的任务同样刷一次（中途作废的节点/状态可能已写盘）。
      if (type === 'job.done' || type === 'job.failed' || type === 'job.cancelled') refreshProjects()
      // 词轴在后台转好了：通知在屏的播放卡立刻重拉，不用等下一次轮询。
      if (type === 'timing.ready') {
        window.dispatchEvent(new Event('af:timing'))
      }
      if (type.startsWith('song.') || type.startsWith('project.')) {
        refreshProjects()
      }
    }, setBackendUp)
    return stop
  }, [projectId, refreshProjects, refreshQueue, refreshMessages])

  useEffect(() => {
    const running = queue?.running
    desktop?.setStatus(running ? `在跑 ${running.action}` : '空闲')
  }, [queue?.running])

  // ── 聊天：没有工程就自动建一个，工程概念不上台面 ──────────
  const ensureProject = useCallback(async (): Promise<Project | null> => {
    if (currentProject) return currentProject
    try {
      const { project } = await api.createProject('我的歌')
      setProjects((prev) => [project, ...prev])
      setProjectId(project.id)
      return project
    } catch {
      return null
    }
  }, [currentProject])

  const send = useCallback(
    async (text: string) => {
      if (!text.trim() || busyRef.current) return
      const project = await ensureProject()
      if (!project) {
        setMessages((prev) => [...prev, { role: 'assistant', text: '后端还没连上，稍等几秒再试。', at: Date.now() }])
        return
      }
      busyRef.current = true
      setBusy(true)
      setMessages((prev) => [...prev, { role: 'user', text, song_id: activeSongId || undefined, at: Date.now() }])
      try {
        // 带上舞台当前这首：用户点着哪首说「改一版」，就改哪首。
        const payload = (await api.chat(text, project.id, activeSongId || '')) as ChatPayload
        const reply = payload.reply
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            text: reply.text,
            at: Date.now(),
            job_id: reply.job_id,
            song_id: reply.song_id,
            status: reply.status,
            options: reply.options || [],
            attachments: reply.attachments || [],
            trace: payload.trace || [],
            thoughts: payload.thoughts || [],
          },
        ])
        refreshQueue()
        refreshProjects()
      } catch (error) {
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            text: `这句话没送出去：${(error as Error).message}`,
            at: Date.now(),
            song_id: activeSongId || undefined,
            status: 'failed',
            options: [],
            attachments: [],
          },
        ])
      } finally {
        busyRef.current = false
        setBusy(false)
      }
    },
    [ensureProject, refreshProjects, refreshQueue, activeSongId],
  )

  const onOption = useCallback((option: Option) => send(option.say), [send])
  const onCancelJob = useCallback(
    async (job: JobRow) => {
      try {
        const res = await api.cancelJob({ job_id: job.id, project_id: job.project_id })
        if (res?.snapshot) setQueue(res.snapshot)
      } catch {
        /* 没撤成就保留现状，刷新后按钮还在，人可以再点一次 */
      } finally {
        refreshQueue()
      }
    },
    [refreshQueue],
  )

  // 失败任务重试：参数是当时归一化好的，原样交给队列再跑一次。
  const retryJob = useCallback(
    async (job: JobRow) => {
      if (!job.song_id || !job.action) return
      try {
        await api.submitJob(job.song_id, job.action, job.params || {})
        refreshQueue()
        refreshProjects()
      } catch {
        /* 重试没排上就让人再点一次，不额外弹错 */
      }
    },
    [refreshQueue, refreshProjects],
  )

  // ── 全局播放器控制：队列切歌、试听单曲都走这里 ───────────
  const playList = useCallback((list: NowPlaying[], index: number) => {
    const item = list[index]
    if (!item) return
    setPlaylist(list)
    setPlayIndex(index)
  }, [])

  const playOne = useCallback(
    (url: string, title: string) => {
      playList([{ url, title, songId: '', state: '试听' }], 0)
    },
    [playList],
  )

  useEffect(() => {
    if (!track) return
    if (!audioRef.current) audioRef.current = new Audio()
    const audio = audioRef.current
    // 聊天这边的试听与曲库的播放器互斥：谁开始放谁接管，另一个自动停。
    claimAudio(audio)
    audio.src = track.url
    audio.play().then(() => setPlaying(true)).catch(() => setPlaying(false))
    setPlayProgress(0)
    setPlayCurrent(0)
    setPlayDuration(0)
  }, [track])

  useEffect(() => {
    const audio = audioRef.current
    if (!audio) return
    const onTime = () => {
      setPlayCurrent(audio.currentTime)
      setPlayDuration(audio.duration || 0)
      setPlayProgress(audio.duration ? audio.currentTime / audio.duration : 0)
    }
    const onEnded = () => {
      setPlaying(false)
      if (playIndex < playlist.length - 1) {
        setPlayIndex((index) => index + 1)
      }
    }
    const onPlay = () => setPlaying(true)
    const onPause = () => setPlaying(false)
    audio.addEventListener('timeupdate', onTime)
    audio.addEventListener('ended', onEnded)
    audio.addEventListener('play', onPlay)
    audio.addEventListener('pause', onPause)
    return () => {
      audio.removeEventListener('timeupdate', onTime)
      audio.removeEventListener('ended', onEnded)
      audio.removeEventListener('play', onPlay)
      audio.removeEventListener('pause', onPause)
    }
  }, [playIndex, playlist.length])

  const playerToggle = useCallback(() => {
    const audio = audioRef.current
    if (!audio) return
    if (audio.paused) {
      claimAudio(audio)
      audio.play().then(() => setPlaying(true)).catch(() => {})
    } else {
      audio.pause()
    }
  }, [])

  // 空格播放/暂停：只在焦点不在输入框、且确实载着音频时接管，
  // 否则会把按钮的空格激活一起吞掉。
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const el = event.target as HTMLElement | null
      const tag = el?.tagName?.toLowerCase()
      if (tag === 'input' || tag === 'textarea' || el?.isContentEditable) return
      if (event.code !== 'Space' || event.metaKey || event.ctrlKey || event.altKey) return
      if (!audioRef.current?.src) return
      event.preventDefault()
      playerToggle()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [playerToggle])

  const playerSeek = useCallback((ratio: number) => {
    const audio = audioRef.current
    if (!audio || !audio.duration) return
    audio.currentTime = ratio * audio.duration
  }, [])

  const playerPrev = useCallback(() => {
    setPlayIndex((index) => Math.max(0, index - 1))
  }, [])

  const playerNext = useCallback(() => {
    setPlayIndex((index) => Math.min(playlist.length - 1, index + 1))
  }, [playlist.length])

  const playerState = {
    playing,
    progress: playProgress,
    current: playCurrent,
    duration: playDuration,
    hasPrev: playIndex > 0,
    hasNext: playIndex < playlist.length - 1,
    onToggle: playerToggle,
    onSeek: playerSeek,
    onPrev: playerPrev,
    onNext: playerNext,
  }

  const backToChat = useCallback(() => setView('chat'), [])

  const renderPage = () => {
    if (view === 'chat') return null
    switch (view) {
      case 'works':
        return (
          <FullPage key="works" title="曲库" subtitle="定稿入库的歌 · 自己的播放器" onClose={backToChat}>
            <WorksView />
          </FullPage>
        )
      case 'post':
        return (
          <FullPage key="post" title="后期工作台" subtitle="Audacity 式多轨视图 · 调音/分轨/母带走制作台" onClose={backToChat}>
            <PostView onBackToChat={backToChat} onAsk={(say) => { setPrefill(say); backToChat() }} />
          </FullPage>
        )
      case 'voice':
        return (
          <FullPage key="voice" title="声音工坊" subtitle="选一首歌 + 选一个音色 → 出这个音色的作品" onClose={backToChat}>
            <VoiceView onPlayOne={playOne} />
          </FullPage>
        )
      case 'settings':
        return (
          <FullPage key="settings" title="设置" subtitle="主题 · 主色调 · 大模型 · 工程管理" onClose={backToChat}>
            <SettingsView />
          </FullPage>
        )
      default:
        return null
    }
  }

  return (
    <TooltipProvider delayDuration={150}>
      <div className="flex h-full flex-col">
        <TitleBar />
        <div className="relative min-h-0 flex-1">
          {/* 后端断连：不装死，明说在重连。EventSource 会自动重试，连上即消。 */}
          {!backendUp && (
            <div className="pointer-events-none absolute inset-x-0 top-2 z-50 flex justify-center">
              <div className="card-float flex items-center gap-2 px-4 py-2 text-xs text-muted-foreground">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-magenta" />
                后端连接断开，正在自动重连…
              </div>
            </div>
          )}
          {/* 主工作区：不是聊天页——左作品栏、中主舞台、右任务工作台。 */}
          <main className="h-full min-h-0">
            <Workbench
              project={currentProject}
              messages={messages}
              snapshot={queue}
              busy={busy}
              activeSongId={activeSongId}
              onPickSong={pickSong}
              onSend={send}
              onOption={onOption}
              onPlay={playOne}
              onCancelJob={onCancelJob}
              onRetryJob={retryJob}
              track={track}
              player={playerState}
              prefill={prefill}
              onPrefillUsed={() => setPrefill('')}
              onNavigate={(next) => setView(next)}
              onRefresh={refreshProjects}
            />
          </main>

          {/* 全屏功能页：曲库 / 后期 / 声音工坊 / 设置。 */}
          {renderPage()}
        </div>
      </div>
    </TooltipProvider>
  )
}
