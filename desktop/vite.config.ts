import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'

// 桌面端：产物放 dist/，由 uvicorn 托管给 Electron 窗口加载（同源 /api、/audio）。
export default defineConfig({
  plugins: [react()],
  base: './',
  resolve: {
    alias: { '@': path.resolve(__dirname, 'src') },
  },
  server: { port: 5178, strictPort: false },
  build: { outDir: 'dist', emptyOutDir: true },
})
