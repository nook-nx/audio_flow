/** 秒 → m:ss。播放器、后期时间轴、播放卡共用一份，别各写各的。 */
export function fmtTime(seconds: number): string {
  if (!Number.isFinite(seconds)) return '0:00'
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${String(s).padStart(2, '0')}`
}

/**
 * 消息时间：今天只给 14:32，昨天给「昨天 14:32」，更早给 11-28 14:32，跨年带年份。
 * 后端 at 是秒级时间戳（0 表示没记），没记就不显示，不编一个假时间。
 */
export function fmtStamp(at?: number): string {
  if (!at || !Number.isFinite(at) || at <= 0) return ''
  const date = new Date(at * 1000)
  const now = new Date()
  const hm = `${String(date.getHours()).padStart(2, '0')}:${String(date.getMinutes()).padStart(2, '0')}`
  const sameDay =
    date.getFullYear() === now.getFullYear()
    && date.getMonth() === now.getMonth()
    && date.getDate() === now.getDate()
  if (sameDay) return hm
  const md = `${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
  if (date.getFullYear() !== now.getFullYear()) return `${date.getFullYear()}-${md} ${hm}`
  return `${md} ${hm}`
}
