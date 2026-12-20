import { useCallback, useEffect, useRef, useState } from 'react'
import { AudioWaveform, Library, MessageSquareText, Play, Pause, SlidersHorizontal, SplitSquareHorizontal, Square, Volume2, VolumeX, Loader2, Headphones } from 'lucide-react'
import * as api from '@/lib/api'
import type { Project } from '@/lib/types'
import { fmtTime } from '@/lib/format'
import { enterUp } from '@/lib/anim'
import { cn } from '@/lib/cn'

interface Props {
  onBackToChat: () => void
  /** 把工具那句诉求带回聊天：预填进输入框，人改两个字就能发。 */
  onAsk?: (say: string) => void
}

interface LibSong {
  id: string
  title: string
}

interface Asset {
  key: string
  label: string
  kind: string
  ready: boolean
  path?: string
  url?: string
  duration_s?: number
  duration?: string
  note?: string
  text?: string
}

const TOOLS = [
  { icon: SlidersHorizontal, label: '调音', say: '把副歌的鼓改轻一点' },
  { icon: SplitSquareHorizontal, label: '分轨', say: '把人声和伴奏拆开' },
  { icon: AudioWaveform, label: '母带', say: '出母带，目标 -14 LUFS' },
]

/** 轨道外观：master 暖金、vocal 玫红、instrumental 青。 */
const TRACK_STYLE: Record<string, { label: string; dot: string }> = {
  master: { label: '母带成品', dot: 'bg-accent' },
  vocal: { label: '人声', dot: 'bg-magenta' },
  instrumental: { label: '伴奏', dot: 'bg-cyan' },
}

/** 后期工作台：Audacity 式多轨视图（魔改），调音/分轨/母带走聊天 agent。 */
export function PostView({ onBackToChat, onAsk }: Props) {
  const [songs, setSongs] = useState<LibSong[]>([])
  const [songId, setSongId] = useState('')
  const [assets, setAssets] = useState<Asset[]>([])
  const [lyrics, setLyrics] = useState('')
  const [loudness, setLoudness] = useState('')
  const [loading, setLoading] = useState(false)
  const [libState, setLibState] = useState<'idle' | 'saving' | 'done' | 'error'>('idle')
  // 曲库里已上架的音频路径，用来判断当前母带是不是已经上过架
  const [libKeys, setLibKeys] = useState<string[]>([])
  const [split, setSplit] = useState<'idle' | 'running' | 'done' | 'error'>('idle')
  const [splitNote, setSplitNote] = useState('')
  // 同歌的历史版本：给母带轨做 A/B。按 song 目录名（sid）从音频路径里认。
  const [allVersions, setAllVersions] = useState<{ id: string; title: string; audio: string }[]>([])

  useEffect(() => {
    api.studioVersions(80)
      .then((data) => {
        const rows = (data.versions || []) as { id?: string; title?: string; audio?: string }[]
        setAllVersions(
          rows
            .filter((row) => row.audio)
            .map((row) => ({ id: String(row.id || ''), title: String(row.title || ''), audio: String(row.audio) })),
        )
      })
      .catch(() => setAllVersions([]))
  }, [])

  const loadSongs = useCallback(async () => {
    try {
      // 只认曲库（confirmed_only），和声音工坊、曲库页同一口径，别把半成品工程都列进来
      const { tracks } = await api.studioTracks(true)
      const list = tracks as { id: string; title: string; audio?: string }[]
      const lib: LibSong[] = list.map((track) => ({ id: String(track.id), title: String(track.title || '未命名') }))
      setSongs(lib)
      setLibKeys(list.map((track) => String(track.audio || '').toLowerCase()).filter(Boolean))
      setSongId((prev) => (lib.some((song) => song.id === prev) ? prev : lib[0]?.id || ''))
    } catch {
      /* noop */
    }
  }, [])

  const loadDetail = useCallback(async (id: string) => {
    if (!id) {
      setAssets([])
      return
    }
    setLoading(true)
    try {
      const detail = await api.trackDetail(id)
      const rows = (detail.assets || []) as Asset[]
      setAssets(rows)
      setLyrics(rows.find((row) => row.key === 'lyrics')?.text || '')
      const master = rows.find((row) => row.key === 'master')
      setLoudness('')
      if (master?.ready && master.path) {
        api.studioLoudness(master.path)
          .then((data) => setLoudness(`${Number(data.integrated_lufs).toFixed(1)} LUFS · ${Number(data.true_peak_dbfs).toFixed(1)} dBTP`))
          .catch(() => setLoudness(''))
      }
    } catch {
      setAssets([])
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadSongs()
  }, [loadSongs])

  useEffect(() => {
    loadDetail(songId)
  }, [songId, loadDetail])

  useEffect(() => {
    const root = document.getElementById('post-root')
    if (root) enterUp(root)
  }, [assets.length])

  const audioTracks = assets.filter((asset) => asset.kind === 'audio' && asset.ready && asset.url)
  const duration = audioTracks[0]?.duration_s || 0
  const selected = songs.find((song) => song.id === songId)
  const masterPath = (audioTracks.find((asset) => asset.key === 'master') || audioTracks[0])?.path || ''
  // 版本列表按歌目录（data/songs/<sid>）认，不按前端 track id。
  const songDirId = (/(?:songs|workflows)[\\/]([^\\/]+)/i.exec(masterPath || '') || [])[1] || ''
  // 当前母带是否已经在曲库里（曲库=架子，后期=工作区）
  const inLib = !!masterPath && libKeys.includes(masterPath.toLowerCase())
  const songVersions = songDirId
    ? allVersions.filter((row) => row.audio.toLowerCase().includes(songDirId.toLowerCase()))
    : []

  // 拆轨：人声/伴奏分开，后面的单独调、单独换声才有东西可动。
  const runSplit = async () => {
    if (!songId || split === 'running') return
    setSplit('running')
    setSplitNote('正在分离人声与伴奏…')
    try {
      const { job_id } = await api.separateTrack(songId)
      const deadline = Date.now() + 20 * 60 * 1000
      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 2500))
        const job = (await api.stemsJob(job_id)) as { state?: string; stage?: string; error?: string }
        if (job.stage) setSplitNote(String(job.stage))
        if (job.state === 'done') {
          setSplit('done')
          setSplitNote('人声和伴奏拆好了')
          await loadDetail(songId)
          return
        }
        if (job.state === 'failed') {
          setSplit('error')
          setSplitNote(String(job.error || '分离失败'))
          return
        }
      }
      setSplit('error')
      setSplitNote('等太久了，过会儿再点一次')
    } catch (exc) {
      setSplit('error')
      setSplitNote(exc instanceof Error ? exc.message : '分轨任务没起来')
    }
  }
  const ticks = Math.max(8, Math.ceil((duration || 180) / 30))

  return (
    <div id="post-root" className="mx-auto flex h-full w-full max-w-[1280px] flex-col gap-4 px-6 pb-6 pt-1">
      {/* 工具条 */}
      <div className="flex items-stretch gap-2">
        <div className="card-float flex items-center gap-2 px-3">
          <div className="tile flex h-8 w-8 items-center justify-center">
            <AudioWaveform className="h-4 w-4" />
          </div>
          <div className="py-1">
            <div className="text-[10px] text-muted-foreground">当前歌曲</div>
            <select
              value={songId}
              onChange={(event) => setSongId(event.target.value)}
              className="max-w-[200px] bg-transparent text-sm font-medium focus:outline-none"
              aria-label="选择歌曲"
            >
              {songs.map((song) => (
                <option key={song.id} value={song.id} className="bg-card">
                  {song.title}
                </option>
              ))}
            </select>
          </div>
        </div>

        {TOOLS.map((tool) => (
          <button
            key={tool.label}
            className="card-float group flex items-center gap-2.5 px-3 py-1.5 transition-transform hover:-translate-y-0.5 disabled:opacity-60"
            disabled={tool.label === '分轨' && split === 'running'}
            onClick={() => {
              if (tool.label === '分轨') {
                runSplit()
                return
              }
              if (onAsk) onAsk(`《${selected?.title || '这首'}》${tool.say}`)
              else onBackToChat()
            }}
            title={
              tool.label === '分轨'
                ? '直接拆成人声 + 伴奏'
                : onAsk
                  ? `回制作台并把「${tool.say}」填进输入框`
                  : `回制作台：${tool.say}`
            }
          >
            <div className="tint flex h-8 w-8 items-center justify-center text-accent transition-transform group-hover:scale-105">
              <tool.icon className="h-4 w-4" />
            </div>
            <div className="text-left">
              <div className="text-xs font-medium text-foreground/90">
                {tool.label === '分轨' && split === 'running' ? '拆轨中…' : tool.label}
              </div>
              <div className="text-[10px] text-muted-foreground">
                {tool.label === '分轨' && splitNote ? splitNote : tool.say}
              </div>
            </div>
          </button>
        ))}

        {/* 收库：后期是工作区，曲库是架子。人要收哪一版，就在这儿点头。 */}
        <button
          className="card-float group flex items-center gap-2.5 px-3 py-1.5 transition-transform hover:-translate-y-0.5 disabled:opacity-50"
          disabled={!masterPath || libState === 'saving' || libState === 'done' || inLib}
          onClick={async () => {
            if (!masterPath) return
            setLibState('saving')
            try {
              const res = await api.songConfirm({ audio: masterPath, title: selected?.title || '' })
              if (res.ok) setLibKeys((prev) => [...prev, masterPath.toLowerCase()])
              setLibState(res.ok ? 'done' : 'error')
            } catch {
              setLibState('error')
            }
          }}
          title={!masterPath ? '这首还没有可入库的音频' : inLib ? '这一版已经在曲库里' : '把这份成品收进曲库'}
        >
          <div className="tint flex h-8 w-8 items-center justify-center text-accent transition-transform group-hover:scale-105">
            <Library className="h-4 w-4" />
          </div>
          <div className="text-left">
            <div className="text-xs font-medium text-foreground/90">
              {libState === 'saving'
                ? '收库中…'
                : inLib || libState === 'done'
                  ? '已在曲库'
                  : '收进曲库'}
            </div>
            <div className="text-[10px] text-muted-foreground">
              {libState === 'error'
                ? '没成，再点一次'
                : inLib
                  ? '换一版母带再来收'
                  : '点头这一版才上架'}
            </div>
          </div>
        </button>

        <span className="flex-1" />
        <span className="flex items-center gap-1.5 self-center text-[10px] text-muted-foreground">
          <MessageSquareText className="h-3 w-3" />
          要改什么，回制作台说一句
        </span>
      </div>

      {/* 多轨编辑器 */}
      <div className="card-float flex min-h-0 flex-1 flex-col overflow-hidden">
        {/* 时间轴 */}
        <div className="flex h-9 shrink-0 items-end pl-[206px] pr-3">
          <div className="relative h-full flex-1">
            {Array.from({ length: ticks }).map((_, index) => (
              <div
                key={index}
                className="absolute bottom-0 flex h-full flex-col justify-end"
                style={{ left: `${(index / (ticks - 1)) * 100}%` }}
              >
                <span className="num mb-0.5 -translate-x-1/2 text-[9px] text-muted-foreground/60">
                  {fmtTime(Math.round((index / (ticks - 1)) * (duration || 180)))}
                </span>
                <span className="h-1.5 w-px bg-secondary/60" />
              </div>
            ))}
          </div>
        </div>

        {/* 轨道区 */}
        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
          {loading && (
            <div className="flex items-center gap-2 px-4 py-6 text-xs text-muted-foreground">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              加载工程素材…
            </div>
          )}

          {!loading && audioTracks.length === 0 && (
            <div className="flex h-full flex-col items-center justify-center gap-4 py-14">
              <div className="tint flex h-14 w-14 items-center justify-center text-accent">
                <AudioWaveform className="h-7 w-7" />
              </div>
              <div className="text-center">
                <div className="text-sm font-medium text-foreground/90">这首还没有音频素材</div>
                <div className="mt-1.5 text-xs text-muted-foreground">
                  回制作台说一句「出个小样」，人声、伴奏、母带就会出现在这里
                </div>
              </div>
            </div>
          )}

          {audioTracks.map((track) => (
            <TrackRow
              key={track.key}
              track={track}
              songTitle={selected?.title || ''}
              versions={track.key === 'master' ? songVersions : []}
            />
          ))}

          {/* 只有母带时别留一片空：明确告诉人下一步是拆轨，并直接能拆。 */}
          {!loading &&
            audioTracks.length > 0 &&
            !audioTracks.some((track) => track.key === 'vocal' || track.key === 'instrumental') && (
              <div className="mt-1 flex items-center gap-3 px-3 py-4">
                <div className="tint flex h-9 w-9 shrink-0 items-center justify-center text-accent">
                  <SplitSquareHorizontal className="h-4 w-4" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-medium text-foreground/90">
                    {split === 'running'
                      ? '正在拆人声和伴奏'
                      : split === 'error'
                        ? '这次没拆成'
                        : '现在只有一条母带'}
                  </div>
                  <div className="mt-0.5 text-[10px] leading-relaxed text-muted-foreground">
                    {splitNote || '拆成人声 + 伴奏，才能单独调音、单独换声；不拆就只有一个整体，只能整首听'}
                  </div>
                </div>
                <button
                  className="bg-accent shrink-0 px-3 py-1.5 text-xs font-medium text-accent-foreground transition-transform hover:scale-[1.03] disabled:opacity-60"
                  disabled={split === 'running'}
                  onClick={runSplit}
                >
                  {split === 'running' ? '拆轨中…' : split === 'done' ? '再拆一次' : '拆开这一版'}
                </button>
              </div>
            )}
        </div>
      </div>

      {/* 状态栏 */}
      <div className="flex items-center gap-2">
        <div className="card-float num flex items-center gap-4 px-3 py-1.5 text-[10px] text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <Headphones className="h-3 w-3 text-accent" />
            {loudness || `时长 ${fmtTime(duration)}`}
          </span>
          <span>ACE-Step 引擎</span>
        </div>
        {lyrics && (
          <div className="card-float min-w-0 flex-1 truncate px-3 py-1.5 text-[10px] text-muted-foreground">
            <span className="text-foreground/70">词：</span>
            {lyrics.split('\n')[0]}
          </div>
        )}
      </div>
    </div>
  )
}

/** 一条轨道：试听 + M/S + 波形（可点跳转）+ 音量 + 停止；母带轨可做版本 A/B 与段落循环。 */
function TrackRow({
  track,
  songTitle,
  versions = [],
}: {
  track: Asset
  songTitle: string
  versions?: { id: string; title: string; audio: string }[]
}) {
  const audioRef = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
  const [solo, setSolo] = useState(false)
  const [volume, setVolume] = useState(0.9)
  const [progress, setProgress] = useState(0)
  const [peaks, setPeaks] = useState<number[]>([])
  const [selected, setSelected] = useState(false)
  // 版本对比：A 是当前这条母带，B 默认取同歌的上一版；切换保留播放位置。
  const [ab, setAb] = useState(false)
  const [aSrc, setASrc] = useState('')
  const [bSrc, setBSrc] = useState('')
  const [side, setSide] = useState<'A' | 'B'>('A')
  const [loop, setLoop] = useState(false)
  const [loopA, setLoopA] = useState(0)
  const [loopB, setLoopB] = useState(0)
  const [duration, setDuration] = useState(0)
  const versionKey = versions.map((item) => item.id).join(',')

  useEffect(() => {
    if (!versions.length) return
    setASrc(versions[0]?.audio || '')
    setBSrc(versions[1]?.audio || versions[0]?.audio || '')
  }, [versionKey])

  const srcOf = (path: string) => (path === track.path ? track.url || api.audioUrl(path) : api.audioUrl(path))

  useEffect(() => {
    if (!track.path) return
    api.studioPeaks(track.path, 200)
      .then((data) => setPeaks(data.peaks || []))
      .catch(() => setPeaks([]))
  }, [track.path])

  const toggle = () => {
    const audio = audioRef.current
    if (!audio) return
    if (audio.paused) {
      audio.play().then(() => setPlaying(true)).catch(() => {})
    } else {
      audio.pause()
      setPlaying(false)
    }
  }

  const stop = () => {
    const audio = audioRef.current
    if (!audio) return
    audio.pause()
    audio.currentTime = 0
    setPlaying(false)
    setProgress(0)
  }

  const style = TRACK_STYLE[track.key] || { label: track.label || track.key, dot: 'bg-accent' }

  // A/B 切换：同一个 audio 换源，位置、音量、播放状态都接着来。
  const swap = () => {
    const audio = audioRef.current
    const next = side === 'A' ? bSrc : aSrc
    if (!audio || !next) return
    const at = audio.currentTime
    const wasPlaying = !audio.paused
    const level = audio.volume
    audio.src = srcOf(next)
    audio.volume = level
    audio.load()
    audio.addEventListener(
      'loadedmetadata',
      () => {
        audio.currentTime = Math.min(at, (audio.duration || at || 0) - 0.05)
        if (wasPlaying) audio.play().then(() => setPlaying(true)).catch(() => {})
      },
      { once: true },
    )
    setSide(side === 'A' ? 'B' : 'A')
  }

  const loopPct = duration > 0 && loopB > loopA
    ? { left: `${(loopA / duration) * 100}%`, width: `${((loopB - loopA) / duration) * 100}%` }
    : null

  return (
    <div className={cn('card-float mb-1.5 transition-transform', selected ? '-translate-y-0.5' : 'hover:-translate-y-0.5')}>
    <div
      className="group flex items-center gap-3 px-3 py-2"
      onClick={() => setSelected((value) => !value)}
    >
      {/* 轨头 */}
      <div className="flex w-[180px] shrink-0 items-center gap-2.5">
        <button
          className={cn(
            'tile flex h-8 w-8 shrink-0 items-center justify-center transition-transform hover:scale-105',
            playing && 'animate-pulse',
          )}
          onClick={(event) => {
            event.stopPropagation()
            toggle()
          }}
          aria-label={`试听${style.label}`}
        >
          {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
        </button>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            <span className={cn('h-1.5 w-1.5 shrink-0 rounded-full', style.dot)} />
            <span className="truncate text-xs font-medium text-foreground/90">{style.label}</span>
          </div>
          <div className="num mt-0.5 text-[9px] text-muted-foreground">{track.duration || '—'}</div>
        </div>
        <button
          className={cn(
            'h-6 w-6 shrink-0 text-[10px] font-bold transition-all',
            muted ? 'bg-[hsl(var(--volt)/0.16)] text-accent' : 'bg-secondary/70 text-muted-foreground hover:text-foreground',
          )}
          onClick={(event) => {
            event.stopPropagation()
            setMuted((value) => !value)
            if (audioRef.current) audioRef.current.muted = !muted
          }}
          title={muted ? '取消静音' : '静音'}
        >
          M
        </button>
        <button
          className={cn(
            'h-6 w-6 shrink-0 text-[10px] font-bold transition-all',
            solo ? 'bg-[hsl(var(--volt)/0.16)] text-accent' : 'bg-secondary/70 text-muted-foreground hover:text-foreground',
          )}
          onClick={(event) => {
            event.stopPropagation()
            setSolo((value) => !value)
          }}
          title={solo ? '取消独听' : '独听这一轨'}
        >
          S
        </button>
      </div>

      {/* 波形 */}
      <div
        className="relative h-12 min-w-0 flex-1 cursor-pointer"
        onClick={(event) => {
          event.stopPropagation()
          const audio = audioRef.current
          if (!audio || !audio.duration) return
          const rect = event.currentTarget.getBoundingClientRect()
          audio.currentTime = ((event.clientX - rect.left) / rect.width) * audio.duration
        }}
        title={`${songTitle} · ${style.label}（点击跳转）`}
      >
        <div className="absolute inset-0 flex items-center gap-[1px]">
          {peaks.length > 0
            ? peaks.map((value, index) => (
                <div
                  key={index}
                  className={cn(
                    'min-w-0 flex-1 transition-colors',
                    index / peaks.length <= progress ? 'bg-accent' : 'bg-[hsl(var(--muted-foreground)/0.32)]',
                    muted && 'opacity-40',
                  )}
                  style={{ height: `${Math.max(14, Math.round(value * 100))}%` }}
                />
              ))
            : Array.from({ length: 48 }).map((_, index) => (
                <div key={index} className="min-w-0 flex-1 bg-secondary/50" style={{ height: `${20 + ((index * 37) % 60)}%` }} />
              ))}
        </div>
        {loopPct && <div className="pointer-events-none absolute inset-y-0 bg-accent/20" style={loopPct} />}
        {progress > 0 && <div className="absolute inset-y-0 w-[2px] bg-magenta" style={{ left: `${progress * 100}%` }} />}
      </div>

      {/* 音量 */}
      <div className="flex w-[110px] shrink-0 items-center gap-2">
        {volume === 0 ? <VolumeX className="h-3.5 w-3.5 shrink-0 text-muted-foreground" /> : <Volume2 className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />}
        <input
          type="range"
          min={0}
          max={1}
          step={0.02}
          value={volume}
          className="min-w-0 flex-1 accent-amber-500"
          onClick={(event) => event.stopPropagation()}
          onChange={(event) => {
            const value = Number(event.target.value)
            setVolume(value)
            if (audioRef.current) audioRef.current.volume = value
          }}
        />
      </div>

      {track.key === 'master' && versions.length > 1 && (
        <button
          className={cn(
            'shrink-0 px-1 text-[10px] font-bold tracking-wide transition-colors',
            ab ? 'text-accent' : 'text-muted-foreground hover:text-foreground',
          )}
          onClick={(event) => {
            event.stopPropagation()
            setAb((value) => !value)
          }}
          title="版本 A/B 对比"
        >
          A/B
        </button>
      )}
      <button
        className="hidden shrink-0 text-muted-foreground transition-colors hover:text-foreground group-hover:block"
        onClick={(event) => {
          event.stopPropagation()
          stop()
        }}
        aria-label="停止"
      >
        <Square className="h-3 w-3" />
      </button>
      <audio
        ref={audioRef}
        src={srcOf(aSrc || track.path || '')}
        onLoadedMetadata={(event) => setDuration(event.currentTarget.duration || 0)}
        onTimeUpdate={(event) => {
          const audio = event.currentTarget
          if (loop && loopB > loopA + 0.2 && audio.currentTime >= loopB) audio.currentTime = loopA
          setProgress(audio.duration ? audio.currentTime / audio.duration : 0)
        }}
        onEnded={() => {
          setPlaying(false)
          setProgress(0)
        }}
      />
    </div>
    {ab && versions.length > 1 && (
      <div
        className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5 px-3 pb-2.5 pt-0.5"
        onClick={(event) => event.stopPropagation()}
      >
        <span className="text-[10px] text-muted-foreground">A</span>
        <select
          className="bg-secondary/60 px-2 py-1 text-[11px] text-foreground outline-none"
          value={aSrc}
          onChange={(event) => setASrc(event.target.value)}
        >
          {versions.map((item) => (
            <option key={item.id} value={item.audio}>
              {item.title}
            </option>
          ))}
        </select>
        <span className="text-[10px] text-muted-foreground">B</span>
        <select
          className="bg-secondary/60 px-2 py-1 text-[11px] text-foreground outline-none"
          value={bSrc}
          onChange={(event) => setBSrc(event.target.value)}
        >
          {versions.map((item) => (
            <option key={item.id} value={item.audio}>
              {item.title}
            </option>
          ))}
        </select>
        <button
          className="bg-[hsl(var(--surface-3))] px-2 py-1 text-[11px] font-medium text-accent transition-colors hover:text-foreground"
          onClick={swap}
          title="同一位置切到另一版"
        >
          切到 {side === 'A' ? 'B' : 'A'}
        </button>
        <span className="num text-[10px] text-muted-foreground">正在放 {side}</span>
        <button
          className="bg-secondary/60 px-2 py-1 text-[10px] text-muted-foreground transition-colors hover:text-foreground"
          onClick={() => setLoopA(Math.max(0, (audioRef.current?.currentTime || 0) - 0.2))}
          title="把当前时间记为循环起点"
        >
          记入点 {loopA ? loopA.toFixed(1) : '—'}
        </button>
        <button
          className="bg-secondary/60 px-2 py-1 text-[10px] text-muted-foreground transition-colors hover:text-foreground"
          onClick={() => setLoopB((audioRef.current?.currentTime || 0) + 0.2)}
          title="把当前时间记为循环终点"
        >
          记出点 {loopB ? loopB.toFixed(1) : '—'}
        </button>
        <button
          className={cn(
            'px-2 py-1 text-[10px] font-medium transition-colors',
            loop ? 'bg-[hsl(var(--volt)/0.16)] text-accent' : 'bg-secondary/60 text-muted-foreground hover:text-foreground',
          )}
          onClick={() => {
            const next = !loop
            setLoop(next)
            if (next && loopB > loopA + 0.2 && audioRef.current) {
              const audio = audioRef.current
              if (audio.currentTime < loopA || audio.currentTime > loopB) audio.currentTime = loopA
              audio.play().then(() => setPlaying(true)).catch(() => {})
            }
          }}
          title="在入点与出点之间循环"
        >
          循环这段
        </button>
      </div>
    )}
    </div>
  )
}
