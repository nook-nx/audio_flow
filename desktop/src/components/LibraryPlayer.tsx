import { useEffect, useRef, useState } from 'react'
import { Disc3, Pause, Play, SkipBack, SkipForward, Volume2 } from 'lucide-react'
import * as api from '@/lib/api'
import { audioUrl } from '@/lib/api'
import { fmtTime } from '@/lib/format'
import { growBars, pulseGlow } from '@/lib/anim'
import { claimAudio, releaseAudio } from '@/lib/audioBus'
import { cn } from '@/lib/cn'

export interface LibraryTrack {
  id: string
  title: string
  audio: string
  state: string
  versions: number
  lyrics: string
}

interface TimingLine {
  text: string
  start: number
  end: number
}

interface Props {
  tracks: LibraryTrack[]
  index: number
  onIndex: (index: number) => void
  loudness: Record<string, string>
}

/**
 * 曲库的播放器：跟聊天气泡里的播放卡是两套东西。
 *
 * 聊天卡是"回执的一部分"（小声、内嵌、三行歌词、单曲）；
 * 这里是演播厅主角：自己的音频元素、自己的队列、自己的进度，
 * 状态不与聊天共享，只在出声上互斥（谁在放谁接管）。
 */
export function LibraryPlayer({ tracks, index, onIndex, loudness }: Props) {
  const audioRef = useRef<HTMLAudioElement>(null)
  const visualRef = useRef<HTMLDivElement>(null)
  const waveRef = useRef<HTMLDivElement>(null)
  const [playing, setPlaying] = useState(false)
  const [current, setCurrent] = useState(0)
  const [duration, setDuration] = useState(0)
  const [volume, setVolume] = useState(1)
  const [peaks, setPeaks] = useState<number[]>([])
  const [lines, setLines] = useState<TimingLine[]>([])

  const track: LibraryTrack | undefined = tracks[index]
  const progress = duration > 0 ? current / duration : 0

  // 换曲：装源、归零、拉波形。自动播放只在用户已经点过播放之后才继续，
  // 进曲库不擅自出声。
  useEffect(() => {
    const audio = audioRef.current
    if (!audio || !track) return
    audio.src = audioUrl(track.audio)
    audio.volume = volume
    setCurrent(0)
    setDuration(0)
    if (playing) {
      claimAudio(audio)
      audio.play().catch(() => setPlaying(false))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [track?.id])

  useEffect(() => {
    if (!track?.audio) {
      setPeaks([])
      return
    }
    let dead = false
    api.studioPeaks(track.audio, 160)
      .then((data) => {
        if (!dead) setPeaks(data.peaks || [])
      })
      .catch(() => {
        if (!dead) setPeaks([])
      })
    return () => {
      dead = true
    }
  }, [track?.audio])

  useEffect(() => {
    if (peaks.length) growBars(waveRef.current)
  }, [peaks.length])

  // 逐字时间轴：曲库也要能跟唱。没就绪就静默重试，不打扰正在听的人。
  useEffect(() => {
    if (!track?.audio) {
      setLines([])
      return
    }
    let dead = false
    let timer = 0
    const ask = () => {
      api.lyricsTiming(track.audio)
        .then((data) => {
          if (dead) return
          const list = Array.isArray(data.lines) ? (data.lines as unknown as TimingLine[]) : []
          if (data.available && list.length) {
            setLines(list)
            return
          }
          timer = window.setTimeout(ask, 12_000)
        })
        .catch(() => {
          if (!dead) timer = window.setTimeout(ask, 15_000)
        })
    }
    ask()
    return () => {
      dead = true
      window.clearTimeout(timer)
    }
  }, [track?.audio])

  const lyricsLines = track?.lyrics
    ? track.lyrics.split('\n').map((line) => line.trim()).filter(Boolean)
    : []
  const timed = lines.length > 0
  const activeIdx = timed
    ? lines.findIndex((line) => current > 0 && current >= line.start && current < line.end)
    : -1
  const scrollLines = timed ? lines.map((line) => line.text) : lyricsLines
  const scrollOff = Math.max(0, activeIdx - 1) * 26

  useEffect(() => {
    if (playing) pulseGlow(visualRef.current)
  }, [playing])

  // 页面离开就别留声音在后台
  useEffect(() => {
    const audio = audioRef.current
    return () => {
      if (audio) {
        audio.pause()
        releaseAudio(audio)
      }
    }
  }, [])

  const toggle = () => {
    const audio = audioRef.current
    if (!audio) return
    if (audio.paused) {
      claimAudio(audio)
      audio.play().then(() => setPlaying(true)).catch(() => setPlaying(false))
    } else {
      audio.pause()
      setPlaying(false)
    }
  }

  const seek = (ratio: number) => {
    const audio = audioRef.current
    if (!audio || !audio.duration) return
    audio.currentTime = ratio * audio.duration
  }

  const go = (delta: number) => {
    const next = Math.min(tracks.length - 1, Math.max(0, index + delta))
    if (next !== index) onIndex(next)
  }

  if (!track) {
    // 空态不摆一张大空卡：深色底上一块大面积实色只会看成一个洞。
    return (
      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-5 text-center">
        <div className="tile flex h-28 w-28 items-center justify-center shadow-soft">
          <Disc3 className="h-12 w-12 opacity-70" />
        </div>
        <div className="text-sm leading-relaxed text-muted-foreground">
          演播厅还空着
          <br />
          定稿入库一首，这里就有主角了
        </div>
      </div>
    )
  }

  return (
    <div className="card-float flex min-h-0 flex-1 flex-col p-8">
      {/* 大视觉：曲库才有的整块主视觉，不是聊天卡那套缩略图 */}
      <div
        ref={visualRef}
        className="cover-soft flex min-h-[160px] flex-1 items-center justify-center will-change-transform"
      >
        <div className="flex flex-col items-center gap-3 px-10 text-center">
          <Disc3 className={cn('h-12 w-12 text-accent/60', playing && 'animate-spin [animation-duration:6s]')} />
          <div className="max-w-full truncate text-4xl font-bold tracking-[-0.02em] text-foreground">
            {track.title}
          </div>
          <div className="num text-xs font-medium tracking-wide text-muted-foreground">
            {track.state}
            {loudness[track.id] ? ` · ${loudness[track.id]}` : ''}
            {` · 第 ${index + 1} / ${tracks.length} 首`}
          </div>
        </div>
      </div>

      {/* 三行滚动歌词：跟唱是听歌的一半，曲库不做成"一个波形加按钮" */}
      {scrollLines.length > 0 && (
        <div className="mt-4 h-[84px] shrink-0 overflow-hidden text-center">
          <div
            className="transition-transform duration-500 ease-out"
            style={{ transform: `translateY(-${scrollOff}px)` }}
          >
            {scrollLines.map((line, lineIndex) => {
              const active = timed && lineIndex === activeIdx
              const near = timed && Math.abs(lineIndex - activeIdx) <= 1
              const idle = !timed || activeIdx < 0
              return (
                <div
                  key={lineIndex}
                  className={cn(
                    'h-[26px] truncate text-[15px] leading-[26px] transition-colors duration-300',
                    active
                      ? 'font-semibold text-accent'
                      : near
                        ? 'text-foreground/45'
                        : idle && lineIndex < 3
                          ? 'text-foreground/75'
                          : 'text-foreground/20',
                  )}
                >
                  {line}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* 大波形 + 进度：曲库的主操作区 */}
      <div className="mt-2 shrink-0">
        {peaks.length > 0 ? (
          <div
            ref={waveRef}
            className="flex h-20 w-full cursor-pointer items-end gap-[2px] overflow-hidden"
            onClick={(event) => {
              const rect = event.currentTarget.getBoundingClientRect()
              seek((event.clientX - rect.left) / rect.width)
            }}
            title="点击跳转"
          >
            {peaks.map((value, barIndex) => (
              <div
                key={barIndex}
                className={cn('min-w-0 flex-1 transition-colors', barIndex / peaks.length <= progress ? 'bg-accent' : 'bg-foreground/20')}
                style={{ height: `${Math.max(16, Math.round(value * 100))}%` }}
              />
            ))}
          </div>
        ) : (
          <div
            className="h-2 w-full cursor-pointer bg-secondary"
            onClick={(event) => {
              const rect = event.currentTarget.getBoundingClientRect()
              seek((event.clientX - rect.left) / rect.width)
            }}
            title="点击跳转"
          >
            <div className="h-full bg-accent" style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
        )}
        <div className="num mt-2.5 flex justify-between text-xs text-muted-foreground">
          <span>{fmtTime(current)}</span>
          <span>{fmtTime(duration)}</span>
        </div>
      </div>

      {/* 大控件 */}
      <div className="mt-4 flex shrink-0 items-center justify-center gap-8">
        <button
          className="text-foreground/70 transition-colors hover:text-foreground disabled:opacity-25"
          onClick={() => go(-1)}
          disabled={index <= 0}
          aria-label="上一首"
        >
          <SkipBack className="h-7 w-7" />
        </button>
        <button
          className="bg-accent flex h-16 w-16 items-center justify-center text-accent-foreground shadow-soft transition-transform hover:scale-105"
          onClick={toggle}
          aria-label={playing ? '暂停' : '播放'}
        >
          {playing ? <Pause className="h-7 w-7" /> : <Play className="h-7 w-7" />}
        </button>
        <button
          className="text-foreground/70 transition-colors hover:text-foreground disabled:opacity-25"
          onClick={() => go(1)}
          disabled={index >= tracks.length - 1}
          aria-label="下一首"
        >
          <SkipForward className="h-7 w-7" />
        </button>
      </div>

      {/* 音量 */}
      <div className="mx-auto mt-4 flex w-[300px] shrink-0 items-center gap-2.5">
        <Volume2 className="h-4 w-4 shrink-0 text-muted-foreground" />
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={volume}
          className="min-w-0 flex-1"
          onChange={(event) => {
            const value = Number(event.target.value)
            setVolume(value)
            if (audioRef.current) audioRef.current.volume = value
          }}
        />
      </div>

      <audio
        ref={audioRef}
        // 时长要等元数据：光靠 timeupdate，没点播放时时间是 0:00 / 0:00。
        onLoadedMetadata={(event) => setDuration(event.currentTarget.duration || 0)}
        onDurationChange={(event) => setDuration(event.currentTarget.duration || 0)}
        onTimeUpdate={(event) => {
          const audio = event.currentTarget
          setCurrent(audio.currentTime)
          setDuration(audio.duration || 0)
        }}
        onEnded={() => {
          if (index < tracks.length - 1) {
            onIndex(index + 1)
          } else {
            setPlaying(false)
            setCurrent(0)
          }
        }}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
      />
    </div>
  )
}
