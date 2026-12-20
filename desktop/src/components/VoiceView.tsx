import { useCallback, useEffect, useState } from 'react'
import { BadgeCheck, Loader2, Mic2, Music4, Sparkles, Upload, Wand2 } from 'lucide-react'
import * as api from '@/lib/api'
import { audioUrl } from '@/lib/api'
import type { Project } from '@/lib/types'
import { enterList, popIn } from '@/lib/anim'
import { cn } from '@/lib/cn'

interface Props {
  onPlayOne: (url: string, title: string) => void
}

interface LibSong {
  id: string
  title: string
  audio: string
}

const F0_METHODS = ['rmvpe', 'crepe', 'harvest', 'pm']

/** 声音工坊全屏页：选一首歌 + 选一个音色 → 出这个音色的作品。 */
export function VoiceView({ onPlayOne }: Props) {
  const [songs, setSongs] = useState<LibSong[]>([])
  const [songId, setSongId] = useState('')
  const [overview, setOverview] = useState<api.VoiceOverview | null>(null)
  const [modelId, setModelId] = useState('')
  const [transpose, setTranspose] = useState(0)
  const [indexRate, setIndexRate] = useState(0.75)
  const [f0, setF0] = useState('rmvpe')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')
  const [jobId, setJobId] = useState('')
  const [jobState, setJobState] = useState('')

  const loadSongs = useCallback(async () => {
    try {
      // 只拿曲库里已定稿入库的歌：换声是成品工序，不该把半成品都列出来。
      const { tracks } = await api.studioTracks(true)
      const lib: LibSong[] = (tracks as { id?: string; title?: string; audio?: string; path?: string }[])
        .map((track) => ({
          id: String(track.id || ''),
          title: String(track.title || '未命名'),
          audio: String(track.audio || track.path || ''),
        }))
        .filter((song) => song.id && song.audio)
      setSongs(lib)
      setSongId((prev) => (lib.some((song) => song.id === prev) ? prev : lib[0]?.id || ''))
    } catch {
      /* noop */
    }
  }, [])

  const loadModels = useCallback(async () => {
    try {
      setOverview(await api.voiceOverview())
    } catch {
      /* noop */
    }
  }, [])

  useEffect(() => {
    loadSongs()
    loadModels()
  }, [loadSongs, loadModels])

  useEffect(() => {
    const root = document.getElementById('voice-root')
    if (root) {
      popIn(root)
      enterList(root.querySelectorAll('[data-card]'))
    }
  }, [songs.length, overview?.models.length])

  // 换声任务轮询
  useEffect(() => {
    if (!jobId) return
    const timer = window.setInterval(async () => {
      try {
        const job = await api.revoiceStatus(jobId)
        const state = String(job.state || '')
        setJobState(`${state} ${String(job.message || job.stage || '')}`.trim())
        if (state === 'done' || state === 'failed') {
          setJobId('')
          setBusy(false)
          if (state === 'done') {
            setNote('换声完成！新作品已入库，去曲库试听。')
          } else {
            setNote(`换声失败：${String(job.message || '')}`)
          }
          loadSongs()
        }
      } catch {
        setJobId('')
        setBusy(false)
      }
    }, 4000)
    return () => window.clearInterval(timer)
  }, [jobId, loadSongs])

  const startRevoice = async () => {
    if (!songId || !modelId) return
    setBusy(true)
    setNote('')
    try {
      const result = await api.revoice(songId, modelId, { transpose, index_rate: indexRate, f0 })
      setJobId(String(result.job_id || ''))
      setJobState('已提交，排队中')
      if (!result.job_id) {
        setBusy(false)
        setNote(String(result.message || '已提交'))
      }
    } catch (error) {
      setBusy(false)
      setNote(`提交失败：${(error as Error).message}`)
    }
  }

  const models = overview?.models || []
  const selectedSong = songs.find((song) => song.id === songId)

  return (
    <div id="voice-root" className="mx-auto flex h-full w-full max-w-[1180px] gap-6 px-6 pb-6 pt-2">
      {/* 左：选歌 */}
      <div className="flex w-[300px] shrink-0 flex-col">
        <div className="mb-2 px-1 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          1 · 选一首歌
        </div>
        <div className="min-h-0 flex-1 space-y-1.5 overflow-y-auto pr-1">
          {songs.map((song) => (
            <button
              key={song.id}
              data-card
              className={cn(
                'card-float lift flex w-full items-center gap-2.5 px-3 py-2.5 text-left',
                songId === song.id && 'tint',
              )}
              onClick={() => setSongId(song.id)}
            >
              <Music4 className={cn('h-4 w-4 shrink-0', songId === song.id ? 'text-accent' : 'text-muted-foreground')} />
              <span className={cn('min-w-0 flex-1 truncate text-xs font-medium', songId === song.id && 'text-accent')}>
                {song.title}
              </span>
              <span
                role="button"
                tabIndex={0}
                className="shrink-0 text-[10px] text-muted-foreground transition-colors hover:text-accent"
                onClick={(event) => {
                  event.stopPropagation()
                  onPlayOne(audioUrl(song.audio), song.title)
                }}
              >
                试听
              </span>
            </button>
          ))}
          {songs.length === 0 && (
            <div className="card-float px-4 py-10 text-center text-xs text-muted-foreground">
              曲库还没有歌。回制作台写一首，定稿入库后会出现在这。
            </div>
          )}
        </div>
      </div>

      {/* 中：音色库 */}
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="mb-2 px-1 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          2 · 选一个音色
        </div>
        {/* 说清楚换声只动人声，省得担心伴奏没了 */}
        <div className="card-float mb-2 px-3.5 py-3 text-[11px] leading-relaxed text-muted-foreground">
          换声只动人声：没拆过轨会先自动分离，成品是「新音色人声 + 原伴奏」，伴奏不会丢。
          {selectedSong ? ` 这次处理《${selectedSong.title}》。` : ''}
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto pr-1">
          <div className="grid grid-cols-2 gap-2 xl:grid-cols-3">
            {models.map((model) => (
              <button
                key={String(model.id)}
                data-card
                className={cn(
                  'card-float lift flex flex-col items-start gap-2 px-3.5 py-3 text-left',
                  modelId === String(model.id) && 'tint',
                )}
                onClick={() => setModelId(String(model.id))}
              >
                <div className="flex w-full items-center gap-2">
                  <span
                    className={cn(
                      'tile flex h-8 w-8 shrink-0 items-center justify-center',
                    )}
                  >
                    <Mic2 className="h-4 w-4" />
                  </span>
                  <span className={cn('min-w-0 flex-1 truncate text-xs font-semibold', modelId === String(model.id) && 'text-accent')}>
                    {String(model.name || model.id)}
                  </span>
                </div>
                <span className="text-[10px] text-muted-foreground">
                  {model.pth ? 'RVC 权重' : '参考声线'}
                  {model.index ? ' · 带 index' : ''}
                </span>
              </button>
            ))}
          </div>
          {models.length === 0 && (
            <div className="card-float px-4 py-10 text-center text-xs leading-relaxed text-muted-foreground">
              还没有音色。
              <br />
              在上传区放一个 RVC 权重（.pth）就能换声。
            </div>
          )}
        </div>
        {/* 上传音色 */}
        <div className="mt-3">
          <UploadModel onDone={loadModels} />
        </div>
      </div>

      {/* 右：参数 + 开跑 */}
      <div className="card-float flex w-[260px] shrink-0 flex-col p-4">
        <div className="mb-3 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          <Wand2 className="h-3 w-3" />
          3 · 参数与开跑
        </div>
        <div className="space-y-4 text-xs">
          <div>
            <div className="mb-1.5 flex justify-between">
              <span className="text-muted-foreground">移调</span>
              <span className="num text-accent">{transpose > 0 ? `+${transpose}` : transpose}</span>
            </div>
            <input
              type="range"
              min={-12}
              max={12}
              step={1}
              value={transpose}
              className="w-full"
              onChange={(event) => setTranspose(Number(event.target.value))}
            />
          </div>
          <div>
            <div className="mb-1.5 flex justify-between">
              <span className="text-muted-foreground">咬合度 index</span>
              <span className="num text-accent">{indexRate.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={indexRate}
              className="w-full"
              onChange={(event) => setIndexRate(Number(event.target.value))}
            />
          </div>
          <div>
            <div className="mb-1.5 text-muted-foreground">音高提取</div>
            <div className="flex flex-wrap gap-1.5">
              {F0_METHODS.map((method) => (
                <button
                  key={method}
                  className={cn(
                    'px-2 py-1 text-[10px] transition-colors',
                    f0 === method ? 'bg-[hsl(var(--volt)/0.16)] text-accent' : 'bg-secondary/70 text-muted-foreground hover:text-foreground',
                  )}
                  onClick={() => setF0(method)}
                >
                  {method}
                </button>
              ))}
            </div>
          </div>
        </div>
        <div className="flex-1" />
        <button
          disabled={!songId || !modelId || busy}
          onClick={startRevoice}
          className="bg-accent flex items-center justify-center gap-1.5 px-3 py-2.5 text-xs font-semibold text-accent-foreground shadow-soft transition-transform hover:scale-[1.02] disabled:opacity-40"
        >
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
          {busy ? '换声中…' : '用这个音色出歌'}
        </button>
        {jobState && (
          <div className="mt-2 flex items-center gap-1.5 text-[11px] text-accent">
            {jobId ? <Loader2 className="h-3 w-3 animate-spin" /> : <BadgeCheck className="h-3 w-3" />}
            {jobState}
          </div>
        )}
        {note && <div className="mt-2 text-[11px] leading-relaxed text-accent">{note}</div>}
        {selectedSong && (
          <div className="mt-3 truncate text-[10px] text-muted-foreground">
            目标：{selectedSong.title}
          </div>
        )}
      </div>
    </div>
  )
}

/** 上传 RVC 音色权重的小卡。 */
function UploadModel({ onDone }: { onDone: () => void }) {
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState('')

  return (
    <div className="card-float flex items-center gap-2 px-3 py-2">
      <Upload className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
      <input
        value={name}
        onChange={(event) => setName(event.target.value)}
        placeholder="音色名（可选）"
        className="h-7 min-w-0 flex-1 bg-transparent text-xs focus:outline-none"
      />
      <label className="shrink-0 cursor-pointer bg-secondary/70 px-2 py-1 text-[10px] text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground">
        <input
          type="file"
          accept=".pth"
          className="hidden"
          onChange={async (event) => {
            const file = event.target.files?.[0]
            if (!file) return
            setBusy(true)
            setNote('')
            try {
              await api.uploadVoiceModel(file, name.trim() || file.name.replace(/\.pth$/i, ''))
              setNote('已入库')
              setName('')
              onDone()
            } catch (error) {
              setNote(`失败：${(error as Error).message}`)
            } finally {
              setBusy(false)
              event.target.value = ''
            }
          }}
        />
        {busy ? '上传中…' : '上传 .pth'}
      </label>
      {note && <span className="shrink-0 text-[10px] text-accent">{note}</span>}
    </div>
  )
}
