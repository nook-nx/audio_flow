import { useEffect, useRef, type ReactNode } from 'react'
import { ArrowLeft } from 'lucide-react'
import { expandFull } from '@/lib/anim'

interface Props {
  title: string
  subtitle?: string
  onClose: () => void
  children: ReactNode
}

/** 全屏功能页：从制作台展开铺满；左上角「返回制作台」或 Esc 关掉它。 */
export function FullPage({ title, subtitle, onClose, children }: Props) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    expandFull(ref.current)
  }, [])

  // Esc 返回制作台：输入框/弹层自己吞掉按键时不抢（它们会 preventDefault）。
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      ref={ref}
      className="absolute inset-0 z-40 flex flex-col bg-background will-change-transform"
    >
      <header className="mx-auto flex w-full max-w-[1180px] items-center gap-3.5 px-6 pb-3 pt-7">
        <button
          onClick={onClose}
          title="返回制作台（Esc）"
          className="flex shrink-0 items-center gap-1.5 bg-secondary/70 px-3 py-2 text-[11.5px] leading-none text-foreground/85 transition-colors hover:bg-secondary hover:text-accent"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          返回制作台
        </button>
        <h1 className="text-[22px] font-semibold leading-none tracking-[-0.02em]">{title}</h1>
        {subtitle && (
          <span className="truncate text-[10px] uppercase leading-none tracking-[0.18em] text-muted-foreground/70">
            {subtitle}
          </span>
        )}
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto">{children}</div>
    </div>
  )
}