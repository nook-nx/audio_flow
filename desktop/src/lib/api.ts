// core + studio/voice/stems/albums 接口客户端。同源：uvicorn 同时托管 dist 与 /api。
import type {
  ChatPayload, ChatSettings, EventMsg, JobRow, MessageRow, Project, QueueSnapshot, SongState,
} from './types'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const body = await response.json()
      detail = String(body.detail || body.error || detail)
    } catch {
      // 保底
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

// ── 聊天（core） ─────────────────────────────────────────
export function chat(text: string, projectId: string, songId = ''): Promise<ChatPayload> {
  return request<ChatPayload>('/api/core/chat', {
    method: 'POST',
    body: JSON.stringify({ text, project_id: projectId, song_id: songId }),
  })
}

export function messages(pid: string): Promise<{ messages: MessageRow[] }> {
  return request(`/api/core/projects/${encodeURIComponent(pid)}/messages`)
}

// ── 工程 / 歌（core） ────────────────────────────────────
export function projects(): Promise<{ projects: Project[] }> {
  return request('/api/core/projects')
}

export function project(pid: string): Promise<{ project: Project }> {
  return request(`/api/core/projects/${encodeURIComponent(pid)}`)
}

export function createProject(title: string): Promise<{ project: Project }> {
  return request('/api/core/projects', {
    method: 'POST',
    body: JSON.stringify({ title }),
  })
}

/** 主舞台切歌：把焦点也挪过去，下一句「这首/它」才指得对。 */
export function setFocus(pid: string, songId: string): Promise<{ ok: boolean; focus_song: string }> {
  return request(`/api/core/projects/${encodeURIComponent(pid)}/focus`, {
    method: 'POST',
    body: JSON.stringify({ song_id: songId }),
  })
}

export function song(sid: string): Promise<{ song: SongState }> {
  return request(`/api/core/songs/${encodeURIComponent(sid)}`)
}

/** 一首歌的质检结果：没过时把 blocking / warning 的真实原因摆出来。 */
export function songReview(sid: string): Promise<{ review: Record<string, unknown> }> {
  return request(`/api/core/songs/${encodeURIComponent(sid)}/review`)
}

// ── 任务队列（core） ─────────────────────────────────────
export function jobs(songId = ''): Promise<QueueSnapshot> {
  const query = songId ? `?sid=${encodeURIComponent(songId)}` : ''
  return request(`/api/core/jobs${query}`)
}

export function cancelJob(body: { job_id?: string; song_id?: string; project_id?: string }) {
  return request<{ job: JobRow | null; snapshot: QueueSnapshot }>('/api/core/jobs/cancel', {
    method: 'POST',
    body: JSON.stringify(body),
  })
}

export function deleteProject(pid: string) {
  return request(`/api/core/projects/${encodeURIComponent(pid)}`, { method: 'DELETE' })
}

// ── 定稿入库：人点头这一版才进作品库 ────────────────────
export function songConfirm(payload: { project_id?: string; version_id?: string; audio?: string; title?: string }) {
  return request<{ ok: boolean; error?: string; song_id?: string; version_id?: string; label?: string; message?: string; library?: boolean }>(
    '/api/song/confirm',
    { method: 'POST', body: JSON.stringify(payload) },
  )
}

/** 问曲库：这份音频是不是已经在架上（曲库独立存储后以它为准）。 */
export function studioLibraryCheck(audio: string) {
  return request<{ ok: boolean; library_audio?: string }>(
    `/api/studio/library/check?audio=${encodeURIComponent(audio)}`,
  )
}

/** 已入库版本本地留痕：重启后播放卡还认得"已入库"，不靠后端再查。 */
const CONFIRM_KEY = 'af.confirmed.v1'

export function isConfirmedPath(path: string): boolean {
  try {
    const list = JSON.parse(localStorage.getItem(CONFIRM_KEY) || '[]') as string[]
    return Array.isArray(list) && list.includes(path)
  } catch {
    return false
  }
}

export function markConfirmedPath(path: string) {
  try {
    const list = JSON.parse(localStorage.getItem(CONFIRM_KEY) || '[]') as string[]
    if (Array.isArray(list) && !list.includes(path)) {
      const next = [...list.slice(-199), path]
      localStorage.setItem(CONFIRM_KEY, JSON.stringify(next))
    }
  } catch {
    // 隐私模式等场景下写不进去就不留痕，不影响主流程
  }
}

export function submitJob(sid: string, action: string, params: Record<string, unknown>) {
  return request<{ job: JobRow }>(`/api/core/songs/${encodeURIComponent(sid)}/jobs`, {
    method: 'POST',
    body: JSON.stringify({ action, params }),
  })
}

// ── SSE 事件流 ───────────────────────────────────────────
export function listenEvents(onEvent: (event: EventMsg) => void, onStatus?: (connected: boolean) => void): () => void {
  const source = new EventSource('/api/core/events')
  if (onStatus) {
    source.onopen = () => onStatus(true)
    source.onerror = () => onStatus(false)
  }
  source.onmessage = (message) => {
    try {
      onEvent(JSON.parse(message.data) as EventMsg)
    } catch {
      // ping 之类的杂音忽略
    }
  }
  return () => source.close()
}

// ── 音频 ─────────────────────────────────────────────────
export function audioUrl(path: string): string {
  return path.startsWith('http') ? path : `/api/audio?path=${encodeURIComponent(path)}`
}

// ── 设置 ─────────────────────────────────────────────────
export function settings(): Promise<ChatSettings> {
  return request('/api/settings')
}

export function setApiKey(apiKey: string) {
  return request('/api/settings/deepseek', {
    method: 'POST',
    body: JSON.stringify({ api_key: apiKey }),
  })
}

export function testChat(): Promise<{ ok: boolean; latency_ms?: number; detail?: string }> {
  return request('/api/settings/deepseek/test', { method: 'POST', body: '{}' })
}

// ── studio：作品 / 预设 / 工程台 / 波形 ────────────────────
export function studioTracks(confirmedOnly = false): Promise<{ tracks: Record<string, unknown>[]; library_size?: number }> {
  return request(`/api/studio/tracks${confirmedOnly ? '?confirmed_only=true' : ''}`)
}

/** 从曲库移出：只撤架子，不删盘上的音频。 */
export function studioLibraryRemove(audio: string): Promise<{ ok: boolean; title?: string }> {
  return request(`/api/studio/library?audio=${encodeURIComponent(audio)}`, { method: 'DELETE' })
}

export interface UsageBucket { key: string; label: string; mb: number }
export interface UsageSong { song_id: string; title: string; mb: number; renders: number }
export interface UsageReport { ok: boolean; total_mb: number; buckets: UsageBucket[]; songs: UsageSong[]; orphan_count?: number; orphan_mb?: number }

export function studioUsage(): Promise<UsageReport> {
  return request('/api/studio/usage')
}

/** 旧渲染移进回收站；曲库、聊天里贴过的、最新一版都不动。 */
export function studioPrune(keep = 2, songId = ''): Promise<{ ok: boolean; moved: number; freed_mb: number; trash: string; orphan_moved?: number; orphan_mb?: number }> {
  return request('/api/studio/usage/prune', { method: 'POST', body: JSON.stringify({ keep, song_id: songId }) })
}

export function emptyTrash(): Promise<{ ok: boolean; freed_mb: number }> {
  return request('/api/studio/usage/trash/empty', { method: 'POST' })
}

/** 清空聊天：只删消息，不碰任何作品/曲库文件（服务端先备份）。 */
export function clearChat(projectId = ''): Promise<{ ok: boolean; removed: number; kept: number }> {
  return request('/api/core/chat/clear', {
    method: 'POST',
    body: JSON.stringify({ project_id: projectId }),
  })
}

/** 就地改词：写回 brief，旧时间轴作废。 */
export function updateLyrics(songId: string, lyrics: string): Promise<{ ok: boolean; lyrics: string }> {
  return request(`/api/core/songs/${encodeURIComponent(songId)}/lyrics`, {
    method: 'POST',
    body: JSON.stringify({ lyrics }),
  })
}

export function studioVersions(limit = 30): Promise<{ versions: Record<string, unknown>[] }> {
  return request(`/api/studio/versions?limit=${limit}`)
}

// ── 客户端缓存：波形/响度/时间轴按 path 记一次，长会话不重复打接口 ──
const dataCache = new Map<string, { value: unknown; at: number }>()

function cached<T>(key: string, load: () => Promise<T>, ttlMs: number): Promise<T> {
  const hit = dataCache.get(key)
  if (hit && Date.now() - hit.at < ttlMs) return Promise.resolve(hit.value as T)
  const promise = load().then((value) => {
    dataCache.set(key, { value, at: Date.now() })
    return value
  })
  promise.catch(() => dataCache.delete(key))
  return promise
}

export function studioPeaks(path: string, bars = 72): Promise<{ peaks: number[]; duration_s?: number }> {
  return cached(
    `peaks:${bars}:${path}`,
    () => request(`/api/studio/peaks?path=${encodeURIComponent(path)}&bars=${bars}`),
    30 * 60_000,
  )
}

export function studioLoudness(path: string): Promise<Record<string, unknown>> {
  return cached(
    `loudness:${path}`,
    () => request(`/api/studio/loudness?path=${encodeURIComponent(path)}`),
    30 * 60_000,
  )
}

export function lyricsTiming(path: string): Promise<Record<string, unknown>> {
  // 时间轴是后台 ASR 生成的：没就绪就只缓存 8 秒，让气泡能自动重试到出来；
  // 就绪后（带 lines）缓存半小时，长会话不重复打接口。
  const key = `timing:${path}`
  const hit = dataCache.get(key)
  if (hit) {
    const ready = Boolean((hit.value as { available?: boolean } | null)?.available)
    if (Date.now() - hit.at < (ready ? 30 * 60_000 : 8_000)) {
      return Promise.resolve(hit.value as Record<string, unknown>)
    }
  }
  const promise = request<Record<string, unknown>>(`/api/studio/lyrics-timing?path=${encodeURIComponent(path)}`)
    .then((value) => {
      dataCache.set(key, { value, at: Date.now() })
      return value
    })
  promise.catch(() => dataCache.delete(key))
  return promise
}

export function trackBackup(trackId: string): Promise<{ exists: boolean; path?: string; size_mb?: number; created_at?: string }> {
  return request(`/api/studio/tracks/${encodeURIComponent(trackId)}/backup`)
}

export function restoreTrack(trackId: string): Promise<Record<string, unknown>> {
  return request(`/api/studio/tracks/${encodeURIComponent(trackId)}/restore`, { method: 'POST', body: '{}' })
}

/** 直接下载成品（浏览器带走，另存为）。 */
export function exportUrl(path: string): string {
  return `/api/studio/export?path=${encodeURIComponent(path)}`
}

/** 一首歌的交付包 zip：成品 + 分轨 + 词 + 时间轴 + brief + 封面。 */
export function bundleUrl(trackId: string): string {
  return `/api/studio/tracks/${encodeURIComponent(trackId)}/bundle`
}

export function trackDetail(trackId: string): Promise<Record<string, unknown>> {
  return request(`/api/studio/tracks/${encodeURIComponent(trackId)}/detail`)
}

// ── 后期：分轨 ───────────────────────────────────────────
export function separateTrack(trackId: string): Promise<{ job_id: string; state: string; reused?: boolean }> {
  return request(`/api/studio/tracks/${encodeURIComponent(trackId)}/separate`, {
    method: 'POST',
    body: '{}',
  })
}

export function stemsJob(jobId: string): Promise<Record<string, unknown>> {
  return request(`/api/studio/stems/jobs/${encodeURIComponent(jobId)}`)
}

// ── 声音工坊：音色 / 换声 / 训练 ──────────────────────────
export interface VoiceOverview {
  root: string
  models: Record<string, unknown>[]
  engine: Record<string, unknown>
  svc: Record<string, unknown>
  demucs: Record<string, unknown>
  pitch_range: number[]
}

export function voiceOverview(): Promise<VoiceOverview> {
  return request('/api/voice/overview')
}

export async function uploadVoiceModel(file: File, name: string): Promise<Record<string, unknown>> {
  const form = new FormData()
  form.append('file', file)
  form.append('name', name)
  const response = await fetch('/api/voice/models', { method: 'POST', body: form })
  if (!response.ok) throw new Error(`上传失败 HTTP ${response.status}`)
  return response.json()
}

export function revoice(
  trackId: string,
  modelId: string,
  opts: { transpose?: number; index_rate?: number; f0?: string; steps?: number } = {},
): Promise<Record<string, unknown>> {
  return request('/api/voice/revoice', {
    method: 'POST',
    body: JSON.stringify({ track_id: trackId, model_id: modelId, ...opts }),
  })
}

export function revoiceStatus(jobId: string): Promise<Record<string, unknown>> {
  return request(`/api/voice/revoice/${encodeURIComponent(jobId)}`)
}

// ── 专辑 / 导出 ──────────────────────────────────────────
export function albums(): Promise<Record<string, unknown>> {
  return request('/api/albums')
}

export function exportAlbum(albumId: string): Promise<Record<string, unknown>> {
  return request(`/api/albums/${encodeURIComponent(albumId)}/export`, { method: 'POST', body: '{}' })
}
