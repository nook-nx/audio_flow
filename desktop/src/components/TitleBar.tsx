import { useEffect, useState } from 'react'
import { Minus, Square, Copy, X } from 'lucide-react'
import { desktop } from '@/lib/desktop'
import { cn } from '@/lib/cn'

/** 自绘标题栏：只挂 logo 和窗口控制，功能入口全在右侧万能区。 */
export function TitleBar() {
  const [maximized, setMaximized] = useState(false)

  useEffect(() => {
    if (!desktop) return
    desktop.isMaximized().then(setMaximized).catch(() => {})
    return desktop.onMaximized(setMaximized)
  }, [])

  return (
    <div className="drag-region flex h-10 items-center justify-between px-4">
      <div className="flex items-center gap-3">
        <div className="grad-brand flex h-[18px] w-[18px] items-center justify-center">
          <span className="text-[10px] font-black text-primary-foreground">A</span>
        </div>
        <span className="text-xs font-semibold tracking-[0.14em] text-foreground/85">AudioFlow</span>
      </div>
      {desktop && (
        <div className="no-drag flex items-center gap-1">
          <button
            className="flex h-7 w-10 items-center justify-center text-muted-foreground hover:bg-secondary hover:text-foreground"
            onClick={desktop.minimize}
            aria-label="最小化"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            className="flex h-7 w-10 items-center justify-center text-muted-foreground hover:bg-secondary hover:text-foreground"
            onClick={desktop.toggleMaximize}
            aria-label={maximized ? '还原' : '最大化'}
          >
            {maximized ? <Copy className="h-3 w-3" /> : <Square className="h-3 w-3" />}
          </button>
          <button
            className={cn(
              'flex h-7 w-10 items-center justify-center text-muted-foreground',
              'hover:bg-destructive hover:text-destructive-foreground',
            )}
            onClick={desktop.close}
            aria-label="关闭"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </div>
  )
}
