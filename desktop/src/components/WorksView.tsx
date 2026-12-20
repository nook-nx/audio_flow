import { useCallback, useEffect, useRef, useState } from 'react'
import { CircleCheck, Download, Gauge, Package, Play, Pause, RotateCcw, Trash2 } from 'lucide-react'
import * as api from '@/lib/api'
import { enterList, popIn } from '@/lib/anim'
import { LibraryPlayer, type LibraryTrack } from '@/components/LibraryPlayer'
import { cn } from '@/lib/cn'

/** 聊天卡用的播放状态形状：曲库播放器独立之后，这一份只服务聊天气泡里的试听。 */
export interface PlayerState {
  playing: boolean
  progress: number
  current: number
  duration: number
  hasPrev: boolean
  hasNext: boolean
  onToggle: () => void
  onSeek: (ratio: number) => void
  onPrev: () => void
  onNext: () => void
}

/** 曲库全屏页：左边是演播厅（独立播放器），右边是窄列表。 */
export function WorksView() {
  const [songs, setSongs] = useState<LibraryTrack[]>([])
  const [albums, setAlbums] = useState<Record<string, unknown>[]>([])
  const [loudness, setLoudness] = useState<Record<string, string>>({})
  const [note, setNote] = useState('')
  const [index, setIndex] = useState(0)
  const [askRemove, setAskRemove] = useState('')
  const listRef = useRef<HTMLDivElement>(null)

  // 曲库只收「定稿入库」的那几首：盘上出过声的素材是后期页的事，
  // 不确认就自动进曲库，等于替人做主。
  const load = useCallback(async () => {
    try {
      const { tracks } = await api.studioTracks(true)
      const lib: LibraryTrack[] = []
      const seen = new Set<string>()
      for (const raw of tracks as Record<string, unknown>[]) {
        // 曲库有自己的副本：播放、下载、移出都对着副本，工程那边怎么清都跟曲库无关
        const audio = String(raw.library_audio || raw.audio || '')
        const id = String(raw.id || '')
        if (!audio || !id || seen.has(id)) continue
        seen.add(id)
        const kind = String(raw.kind || '')
        const versions = Array.isArray(raw.versions) ? raw.versions.length : 0
        lib.push({
          id,
          title: String(raw.title || '未命名'),
          audio,
          versions,
          lyrics: String(raw.lyrics || ''),
          state: kind === 'voice' || kind === 'revoice' ? '已入库 · 换声' : '已入库',
        })
        api.studioLoudness(audio)
          .then((data) => setLoudness((prev) => ({ ...prev, [id]: `${Number(data.integrated_lufs).toFixed(1)} LUFS · ${Number(data.true_peak_dbfs).toFixed(1)} dBTP` })))
          .catch(() => {})
      }
      setSongs(lib)
      setIndex((prev) => (prev < lib.length ? prev : 0))
      const data = await api.albums()
      setAlbums((data.albums || []) as Record<string, unknown>[])
    } catch {
      /* noop */
    }
  }, [])

  useEffect(() => {
    load()
  }, [load])

  // 入场动画只跑一次：删一首就整页重放缩放入场，看着像整个页面重载了。
  const entered = useRef(false)
  useEffect(() => {
    const root = document.getElementById('works-root')
    if (!root || entered.current || !songs.length) return
    entered.current = true
    popIn(root)
    enterList(root.querySelectorAll('[data-card]'))
  }, [songs.length])

  // 移除：本地先撤，不重拉全量、不重播动画、不打断正在放的那首。
  const removeOne = async (song: LibraryTrack) => {
    const before = songs
    const at = songs.findIndex((row) => row.id === song.id)
    const next = songs.filter((row) => row.id !== song.id)
    setSongs(next)
    setIndex((prev) => {
      if (at < 0) return prev
      if (at < prev) return prev - 1
      return Math.min(prev, Math.max(0, next.length - 1))
    })
    setNote(`已移出《${song.title}》`)
    try {
      await api.studioLibraryRemove(song.audio)
    } catch (error) {
      setSongs(before)
      setNote(`移出失败：${(error as Error).message}`)
    }
  }

  const current = songs[index]

  return (
    <div id="works-root" className="mx-auto flex h-full w-full max-w-[1180px] gap-5 px-6 pb-6 pt-2">
      {/* 主角：独立播放器（自己的音频、队列、进度，不跟聊天卡共用） */}
      <div className="flex min-w-0 flex-1 flex-col">
        <LibraryPlayer tracks={songs} index={index} onIndex={setIndex} loudness={loudness} />

        {/* 专辑：底部一排，配角 */}
        <div className="mt-4">
          <div className="mb-2 flex items-center gap-1.5 px-1 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
            <Gauge className="h-3 w-3" />
            专辑
          </div>
          {albums.length === 0 ? (
            <div className="px-1 text-[11px] leading-relaxed text-muted-foreground/70">
              还没有专辑。回制作台说「把《A》《B》拼成一张专辑」。
            </div>
          ) : (
            <div className="flex flex-wrap gap-2">
              {albums.map((album) => (
                <div key={String(album.id)} className="group card-float flex items-center gap-2 px-3 py-1.5">
                  <CircleCheck className="h-3.5 w-3.5 shrink-0 text-accent" />
                  <span className="max-w-[180px] truncate text-xs text-foreground/90">
                    {String(album.title || '未命名专辑')}
                  </span>
                  <span className="num shrink-0 text-[10px] text-muted-foreground">
                    {((album.track_ids || []) as string[]).length} 首
                  </span>
                  <button
                    className="hidden shrink-0 bg-secondary/70 px-2 py-0.5 text-[10px] transition-colors hover:bg-secondary hover:text-accent group-hover:block"
                    onClick={async () => {
                      try {
                        const result = await api.exportAlbum(String(album.id))
                        setNote(`导出完成：${String(result.path || result.output || '')}`)
                      } catch (error) {
                        setNote(`导出失败：${(error as Error).message}`)
                      }
                    }}
                  >
                    导出
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* 配角：右侧窄列表 */}
      <div className="flex w-[280px] shrink-0 flex-col">
        <div className="mb-2 flex items-center justify-between px-2.5 text-[10px] font-medium uppercase tracking-[0.18em] text-muted-foreground/80">
          <span>歌曲 · {songs.length}</span>
          {note && <span className="text-accent normal-case tracking-normal">{note}</span>}
        </div>
        <div ref={listRef} className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
          {songs.length === 0 && (
            <div className="card-float px-4 py-10 text-center text-xs leading-relaxed text-muted-foreground">
              曲库是空的。
              <br />
              只有你点过「定稿入库」的歌才会进来，
              <br />
              随便出的一版不会自己占位。
            </div>
          )}
          {songs.map((song, rowIndex) => {
            const active = current?.id === song.id
            return (
              <button
                key={song.id}
                data-card
                className={cn(
                  'group card-float flex w-full items-center gap-2.5 px-2.5 py-2 text-left',
                  active && 'tint',
                )}
                onClick={() => setIndex(rowIndex)}
              >
                <span className="num inline-block w-6 shrink-0 text-right text-[10px] leading-none text-muted-foreground/80">{rowIndex + 1}</span>
                <span
                  className={cn(
                    'flex h-6 w-6 shrink-0 items-center justify-center text-foreground/80',
                    active ? 'bg-[hsl(var(--volt)/0.18)] text-accent' : 'bg-secondary/60',
                  )}
                >
                  <Play className="h-3 w-3" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className={cn('block truncate text-[11px] font-medium leading-tight', active && 'text-accent')}>{song.title}</span>
                  <span className="num mt-0.5 block truncate text-[9px] leading-none text-muted-foreground">
                    {song.versions > 0 ? `v${song.versions} · ` : ''}{song.state}
                  </span>
                </span>
                {/* 操作常驻：藏到 hover 里等于没有（人根本不知道能删） */}
                <span className="flex shrink-0 items-center gap-0.5 opacity-65 transition-opacity group-hover:opacity-100">
                  <a href={api.exportUrl(song.audio)} download title="下载成品">
                    <span className="flex h-5 w-5 items-center justify-center bg-secondary/70 text-muted-foreground hover:text-accent">
                      <Download className="h-2.5 w-2.5" />
                    </span>
                  </a>
                  <a href={api.bundleUrl(song.id)} download title="打包下载">
                    <span className="flex h-5 w-5 items-center justify-center bg-secondary/70 text-muted-foreground hover:text-accent">
                      <Package className="h-2.5 w-2.5" />
                    </span>
                  </a>
                  <span
                    className="flex h-5 w-5 cursor-pointer items-center justify-center bg-secondary/70 text-muted-foreground hover:text-accent"
                    title="回滚到备份"
                    onClick={async (event) => {
                      event.stopPropagation()
                      const backup = await api.trackBackup(song.id)
                      if (!backup.exists) {
                        setNote('没有可回滚的备份')
                        return
                      }
                      await api.restoreTrack(song.id)
                      setNote('已回滚')
                      load()
                    }}
                  >
                    <RotateCcw className="h-2.5 w-2.5" />
                  </span>
                  <span
                    className={cn(
                      'flex h-5 items-center justify-center px-1.5 text-[9px]',
                      askRemove === song.id
                        ? 'bg-magenta/20 text-magenta'
                        : 'w-5 bg-secondary/70 text-muted-foreground hover:text-magenta',
                    )}
                    title={askRemove === song.id ? '再点一次：移出曲库（删曲库副本，工程文件不动）' : '从曲库移出'}
                    onClick={async (event) => {
                      event.stopPropagation()
                      if (askRemove !== song.id) {
                        setAskRemove(song.id)
                        window.setTimeout(() => setAskRemove((now) => (now === song.id ? '' : now)), 3000)
                        return
                      }
                      setAskRemove('')
                      removeOne(song)
                    }}
                  >
                    {askRemove === song.id ? '确定' : <Trash2 className="h-2.5 w-2.5" />}
                  </span>
                </span>
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}
