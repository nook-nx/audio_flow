export type ThemeMode = 'dark' | 'light'
export type AccentId = 'amber' | 'rose' | 'cyan' | 'violet' | 'lime'

export const ACCENTS: { id: AccentId; label: string; swatch: string }[] = [
  { id: 'amber', label: '琥珀', swatch: 'hsl(32 94% 56%)' },
  { id: 'rose', label: '玫红', swatch: 'hsl(338 78% 60%)' },
  { id: 'cyan', label: '青蓝', swatch: 'hsl(188 74% 52%)' },
  { id: 'violet', label: '紫罗兰', swatch: 'hsl(262 74% 64%)' },
  { id: 'lime', label: '青柠', swatch: 'hsl(84 68% 54%)' },
]

const THEME_KEY = 'audioflow.theme'
const ACCENT_KEY = 'audioflow.accent'

export function readTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_KEY)
    if (saved === 'light' || saved === 'dark') return saved
  } catch {
    // localStorage 不可用时用默认
  }
  return 'dark'
}

export function readAccent(): AccentId {
  try {
    const saved = localStorage.getItem(ACCENT_KEY)
    if (ACCENTS.some((item) => item.id === saved)) return saved as AccentId
  } catch {
    // 默认
  }
  return 'amber'
}

/** 把主题与主色调写进 <html data-theme data-accent>，并持久化。 */
export function applyTheme(theme: ThemeMode, accent: AccentId) {
  document.documentElement.dataset.theme = theme
  document.documentElement.dataset.accent = accent
  try {
    localStorage.setItem(THEME_KEY, theme)
    localStorage.setItem(ACCENT_KEY, accent)
  } catch {
    // 忽略
  }
}

/** 应用启动时调用一次。 */
export function initTheme() {
  applyTheme(readTheme(), readAccent())
}
