// 后端接口的数据形状（interface/core_api.py 的返回）
export interface Option {
  label: string
  say: string
}

export interface Reply {
  text: string
  status: string // queued/running/done/failed/cancelled/ask/blocked/chat
  job_id: string
  job_ids?: string[]
  song_id: string
  options: Option[]
  attachments: string[]
}

export interface JobRow {
  id: string
  action: string
  song_id: string
  project_id: string
  status: string // queued/running/done/failed/cancelled
  /** 在跑的任务已收到「中断」指令，等引擎子进程退干净后落 cancelled */
  cancel_requested?: boolean
  stage?: string
  /** 当前节点内部引擎自报进度 0~1；null/缺失 = 这一步没有百分比（如加载模型） */
  progress?: number | null
  /** 当前节点引擎阶段文案（英文原文，前端翻译展示） */
  detail?: string
  /** 节点切换时间戳：[{stage, at}]，算每个节点真实耗时用 */
  stage_log?: { stage: string; at: number }[]
  elapsed?: number
  params?: Record<string, unknown>
  result?: Record<string, unknown>
  position?: number
  error?: string
  created_at?: number
  started_at?: number
  finished_at?: number
}

// 当前在放的那首歌（聊天播放卡、曲库播放器共用）
export interface NowPlaying {
  url: string
  title: string
  songId: string
  state: string
}

export interface SongState {
  id: string
  project_id: string
  title: string
  nodes: Record<string, string>
  audio: string
  render: string
  versions: number
  updated_at: number
  /** 主舞台展示用：设定与词稿（来自 brief.json） */
  lyrics?: string
  style?: string
  bpm?: number | null
  duration?: number | null
  target_voice?: string
  intent?: string
}

export interface Project {
  id: string
  title: string
  current_song: string
  focus_song: string
  songs: SongState[]
  song_count: number
  created_at: number
  updated_at: number
}

export interface TraceStep {
  tool: string
  args: Record<string, unknown>
  result: Record<string, unknown>
}

export interface MessageRow {
  role: 'user' | 'assistant'
  text: string
  at: number
  job_id?: string
  song_id?: string
  status?: string
  options?: Option[]
  attachments?: string[]
  /** 词是结构化内容：后端单独给，正文里已经剥掉了，前端只负责画卡。 */
  lyrics?: string
  trace?: TraceStep[]
  thoughts?: string[]
}

export interface ChatPayload {
  reply: Reply
  plan: Record<string, unknown>
  job: JobRow | null
  jobs?: JobRow[]
  snapshot?: { running: JobRow | null; queue_len: number }
  trace?: TraceStep[]
  thoughts?: string[]
  source?: string
}

export interface QueueSnapshot {
  running: JobRow | null
  queue: JobRow[]
  queue_len: number
  recent: JobRow[]
  song_running?: JobRow | null
  song_queue?: JobRow[]
  song_queue_len?: number
}

export interface EventMsg {
  seq: number
  type: string
  at: number
  [key: string]: unknown
}

export interface ChatSettings {
  chat: {
    configured: boolean
    key_hint: string | null
    model: string | null
    base_url: string | null
  }
  env_file: string
  env_file_exists: boolean
  data_dir: string
}
