// 桌面壳桥（electron/preload.cjs 暴露的 window.audioflow）
export interface AudioFlowBridge {
  isDesktop: boolean
  platform: string
  minimize: () => void
  toggleMaximize: () => void
  close: () => void
  isMaximized: () => Promise<boolean>
  onMaximized: (callback: (maximized: boolean) => void) => () => void
  setStatus: (status: string) => void
}

declare global {
  interface Window {
    audioflow?: AudioFlowBridge
  }
}

export const desktop: AudioFlowBridge | undefined =
  typeof window !== 'undefined' ? window.audioflow : undefined

export const isDesktop = Boolean(desktop?.isDesktop)
