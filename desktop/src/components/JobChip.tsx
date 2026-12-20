import { useEffect, useRef } from 'react'
import type { JobRow } from '@/lib/types'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { sweep } from '@/lib/anim'
import { X } from 'lucide-react'

export const ACTION_LABEL: Record<string, string> = {
  start: '出整版',
  demo: '出小样',
  tune: '改一版',
  master: '出母带',
  lyrics: '写词',
  stems: '分轨',
}

export const STATUS_LABEL: Record<string, string> = {
  queued: '排队中',
  running: '在跑',
  done: '完成',
  failed: '失败',
  cancelled: '已中断',
}

function statusVariant(status: string): 'volt' | 'running' | 'failed' | 'secondary' | 'magenta' {
  if (status === 'done') return 'volt'
  if (status === 'running') return 'running'
  if (status === 'failed') return 'failed'
  if (status === 'cancelled') return 'secondary'
  return 'magenta'
}

/** 一条任务的实况徽标：动作 + 状态 + 队列位次；排队中的可撤。 */
export function JobChip({ job, onCancel }: { job: JobRow | null; onCancel?: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    sweep(ref.current)
  }, [])
  if (!job) return null
  const action = ACTION_LABEL[job.action] || job.action
  const status = STATUS_LABEL[job.status] || job.status
  return (
    <div ref={ref} className="flex items-center gap-1.5 bg-secondary/60 px-2 py-1 text-xs">
      <span className="font-medium text-foreground/90">{action}</span>
      <Badge variant={statusVariant(job.status)}>{status}</Badge>
      {job.status === 'queued' && typeof job.position === 'number' && job.position > 0 && (
        <span className="text-muted-foreground">排第 {job.position} 位</span>
      )}
      {job.status === 'failed' && job.error && (
        <span className="max-w-[220px] truncate text-destructive">{job.error}</span>
      )}
      {job.status === 'queued' && onCancel && (
        <Button variant="ghost" size="sm" className="h-5 px-1.5 text-muted-foreground" onClick={onCancel}>
          <X className="h-3 w-3" />
          撤
        </Button>
      )}
    </div>
  )
}
