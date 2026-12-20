/**
 * 桌面壳暴露给页面的全部能力——就这几个，不多给。
 *
 * 页面（React）与主进程之间只过这个桥，没有 nodeIntegration，没有远程模块。
 * 浏览器里打开时 `window.audioflow` 是 undefined，前端据此决定要不要画
 * 那三个窗口按钮：**不画假按钮**，点了没反应比没有更糟。
 */
const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('audioflow', {
  isDesktop: true,
  platform: process.platform,

  minimize: () => ipcRenderer.send('window:minimize'),
  toggleMaximize: () => ipcRenderer.send('window:toggle-maximize'),
  close: () => ipcRenderer.send('window:close'),

  isMaximized: () => ipcRenderer.invoke('window:is-maximized'),
  /** 订阅最大化状态；返回退订函数（组件卸载时调用）。 */
  onMaximized: (callback) => {
    const handler = (_event, value) => callback(Boolean(value))
    ipcRenderer.on('window:maximized', handler)
    return () => ipcRenderer.removeListener('window:maximized', handler)
  },

  /**
   * 报告"现在在跑什么"。托盘提示、关窗前的提醒、退出前的确认都读它。
   * 单向发送：主进程不需要回话，界面也不该等它。
   */
  setStatus: (status) => ipcRenderer.send('app:status', status),
})
