/**
 * AudioFlow 桌面壳（Electron 主进程）。
 *
 * 它做三件事，顺序不能乱：
 *   1. 探一个空闲端口，把 python -m uvicorn 拉起来（uvicorn 同时托管 dist 与 /api）；
 *   2. 轮询 /api/health，真的能应答了才显示窗口 —— 先 show:false 是为了不让人
 *      看到一个白屏在那里闪；
 *   3. 窗口活着的时候后端必须活着；窗口死了后端必须死。
 *
 * 这里任何一步失败都要弹出来，不许留一个空窗口让人猜。配置见文件末尾的注释。
 */
const {
  app, BrowserWindow, ipcMain, dialog, shell, screen, Menu, Tray, nativeImage,
} = require('electron')
const { spawn, spawnSync } = require('node:child_process')
const net = require('node:net')
const path = require('node:path')
const fs = require('node:fs')

// 有些环境（编辑器终端、CI、别的 Electron 应用拉起的子 shell）会设
// ELECTRON_RUN_AS_NODE=1。那会让 electron.exe 退化成纯 Node：能跑这个文件，
// 但 `require('electron')` 只返回一个路径字符串，于是报
// "Cannot read properties of undefined (reading 'requestSingleInstanceLock')"——
// 一个完全指不到病根的错误。这里提前说清楚。
if (!process.versions.electron) {
  console.error(
    '这个进程不是 Electron（process.versions.electron 为空）。\n' +
      '多半是环境里设了 ELECTRON_RUN_AS_NODE=1：清掉它再启动，例如\n' +
      '    unset ELECTRON_RUN_AS_NODE && npm run desktop\n',
  )
  process.exit(1)
}

// 统一 productName：不设的话 userData 会沿用 package.json 的 name（audioflow-web），
// 装过旧版的人再装新版就变成两份数据目录。放在任何 getPath 之前。
app.setName('AudioFlow')

// 打包后代码在 resources/backend（只读），源码运行时在项目根。
// 两种情况下 backends 的相对布局一致：ROOT/desktop/dist、ROOT/audio_agent、ROOT/interface。
const PACKAGED = app.isPackaged
const ROOT = PACKAGED
  ? path.join(process.resourcesPath, 'backend')
  : path.resolve(__dirname, '..', '..') // E:\AudioFlow
const DIST_INDEX = path.join(ROOT, 'desktop', 'dist', 'index.html')
const STATE_FILE = () => path.join(app.getPath('userData'), 'window-state.json')
const LOG_FILE = () => path.join(app.getPath('userData'), 'main.log')
// 后端实际把档案/渲染产物写到这里（打包后是用户数据目录，源码树里是 ./data）。
// 托盘菜单里"打开数据目录"要指的正是它，不是安装目录。
const DATA_DIR = () =>
  PACKAGED ? path.join(app.getPath('userData'), 'data') : path.join(ROOT, 'data')

/**
 * 主进程日志。安装版没有控制台：启动失败时用户只看到"双击没反应"，
 * 而我们连它死在哪一步都不知道。写到 userData 下，出问题先看这个文件。
 */
function log(...parts) {
  const line = `[${new Date().toISOString()}] ${parts.join(' ')}`
  try {
    const file = LOG_FILE()
    fs.mkdirSync(path.dirname(file), { recursive: true })
    fs.appendFileSync(file, line + '\n')
  } catch {
    // 日志写不了不能把启动本身弄死
  }
  if (!app.isPackaged) console.log(line)
}

const HEALTH_TIMEOUT_MS = 120_000
const HEALTH_POLL_MS = 250

/** 后端 stdout/stderr 的尾巴。出错时整段贴进对话框——比"启动失败"四个字有用得多。 */
const backendLog = []
function collect(chunk) {
  const text = chunk.toString('utf8')
  for (const line of text.split(/\r?\n/)) {
    if (line.trim()) backendLog.push(line)
  }
  if (backendLog.length > 400) backendLog.splice(0, backendLog.length - 400)
}
const tailLog = (lines = 18) => backendLog.slice(-lines).join('\n')

let mainWindow = null
let backend = null
let backendPort = 0
let quitting = false

/* ── 托盘 ────────────────────────────────────────────────────────────────
 *
 * 托盘不是装饰。无边框窗口上那个 × 的语义在桌面应用里本来就有两种：关掉这个
 * 窗口，或者退出这个程序。这里选第一种，理由只有一条——**后端是个要跑几分钟
 * 的进程**，误关一次等于把一整轮创作连着模型一起掐掉。
 *
 * 但"关窗不退出"必须配一条相反的义务：**不能让人以为已经退出了**。
 * 所以跑着的时候第一次收进托盘会说一句，托盘菜单里退出写的是"退出（先停后端）"，
 * 真退出前还要确认一次。悄悄留一个后台进程，比直接退出更糟。
 */
let tray = null
// 渲染层报上来的运行状态。只有一个用途：托盘提示与退出前的确认。
let trayStatus = { state: 'idle', label: '待命' }
const BUSY_STATES = new Set(['running', 'waiting'])
const isBusy = () => BUSY_STATES.has(trayStatus.state)
let hideHintShown = false

function trayIconFile() {
  const candidates = [
    // 打包后由 extraResources 放到 resources/icon.ico
    path.join(process.resourcesPath ?? '', 'icon.ico'),
    // 源码树
    path.join(ROOT, 'desktop', 'electron', 'icon.ico'),
    path.join(app.getAppPath(), 'build', 'icon.ico'),
  ]
  for (const candidate of candidates) {
    try {
      if (!fs.existsSync(candidate)) continue
      const image = nativeImage.createFromPath(candidate)
      if (!image.isEmpty()) return image
    } catch {
      // 换下一个候选
    }
  }
  return null
}

async function resolveTrayIcon() {
  const direct = trayIconFile()
  if (direct) return direct
  // 兜底：从 exe 本身抠图标。装完之后 resources 里没有 ico 也能有托盘。
  try {
    const icon = await app.getFileIcon(process.execPath, { size: 'small' })
    if (!icon.isEmpty()) return icon
  } catch {
    // 抠不出来就是没有
  }
  return null
}

function showMainWindow() {
  if (!mainWindow || mainWindow.isDestroyed()) return
  if (mainWindow.isMinimized()) mainWindow.restore()
  mainWindow.show()
  mainWindow.focus()
}

function openDataDir() {
  const dir = DATA_DIR()
  log(`托盘：打开数据目录 ${dir}`)
  try {
    fs.mkdirSync(dir, { recursive: true })
  } catch (error) {
    log(`建不出数据目录 ${dir}：${error.message}`)
  }
  shell.openPath(dir).then((failure) => {
    if (failure) dialog.showErrorBox('打不开数据目录', `${dir}\n\n${failure}`)
  })
}

/** 退出：跑着的时候先问一句。这不是啰嗦，是"不许静默掐断"的唯一落点。 */
function quitFromTray() {
  if (isBusy()) {
    const choice = dialog.showMessageBoxSync(mainWindow ?? undefined, {
      type: 'warning',
      title: '它还在跑',
      message: '现在退出会先停掉后端',
      detail:
        `当前状态：${trayStatus.label}\n\n` +
        '停掉的这一轮会留下未完成的 ACE 项目；已经在渲染的中间产物可能就没了。',
      buttons: ['停掉后端并退出', '继续跑（收进托盘）'],
      defaultId: 1,
      cancelId: 1,
    })
    if (choice !== 0) return
  }
  log('托盘：退出')
  app.quit()
}

function trayMenuTemplate() {
  const items = [
    { label: `状态：${trayStatus.label}`, enabled: false },
    { type: 'separator' },
    { label: '打开主窗口', click: showMainWindow },
    { label: '打开数据目录', click: openDataDir },
    { label: '打开日志', click: () => shell.openPath(LOG_FILE()) },
    { type: 'separator' },
    { label: '退出（先停后端）', click: quitFromTray },
  ]
  return items
}

function updateTray() {
  if (!tray || tray.isDestroyed()) return
  tray.setToolTip(`AudioFlow · ${trayStatus.label}`)
  tray.setContextMenu(Menu.buildFromTemplate(trayMenuTemplate()))
}

async function createTray() {
  if (tray) return tray
  const icon = await resolveTrayIcon()
  if (!icon) {
    // 没有托盘就没有"关窗到托盘"这回事：宁可让关窗照旧退出，也不能让人
    // 关掉窗口之后再也找不到它。
    log('托盘图标拿不到：关窗按退出处理，菜单里也没有托盘项')
    return null
  }
  tray = new Tray(icon)
  tray.on('click', showMainWindow)
  tray.on('double-click', showMainWindow)
  updateTray()
  // 记录一次图标真的被系统接下了（bounds 非空）。安装版没有控制台，
  // "托盘到底有没有"只能靠这一行日志回答。
  log(`托盘就绪 bounds=${JSON.stringify(tray.getBounds())}`)
  log(`托盘菜单：${trayMenuTemplate().map((item) => item.label ?? '—').join(' / ')}`)
  return tray
}

/** 收进托盘。跑着才提示，待命时安静地收起来——每次都弹就变成噪音了。 */
function hideToTray() {
  if (!mainWindow) return
  log(`收进托盘（状态 ${trayStatus.state}）`)
  if (isBusy() && !hideHintShown) {
    hideHintShown = true
    dialog.showMessageBoxSync(mainWindow, {
      type: 'info',
      title: '收进托盘了',
      message: '它还在跑，所以没有退出',
      detail:
        `当前状态：${trayStatus.label}\n\n` +
        '窗口已经收进托盘，后端继续跑，跑完你再打开看结果。\n' +
        '要真的退出，用托盘菜单里的「退出（先停后端）」。',
      buttons: ['知道了'],
    })
  }
  mainWindow.hide()
}

/** 找一个空闲端口。关掉监听再交给 uvicorn 有极小的竞态，但比写死 8765 好：
 *  写死的话，用户开着上一份没退干净的后端就再也起不来了。 */
function freePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.unref()
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address()
      server.close(() => resolve(port))
    })
  })
}

/**
 * 找 Python。
 *
 * 不能只写 `spawn('python')`：安装版由资源管理器启动，继承的是 Explorer 的 PATH，
 * 和终端里的 PATH 不是一回事。实测打包版第一次跑就退 9009（命令未找到），
 * 而终端里 `python` 明明好好的。所以这里自己按顺序找，找到能跑的那个再用。
 */
function latestChild(base, leaf) {
  try {
    // 不能用 readdirSync(withFileTypes).isDirectory()：安装位置的目录常是符号链接
    // 或 junction，Dirent 不跟随链接，会把它们全部判成"不是目录"，于是候选列表看着
    // 非空、实际一个也选不出来（实测 `.workbuddy` 下的 python 就是这样）。
    // 直接 statSync 候选文件，跟随链接。
    const names = fs.readdirSync(base).sort().reverse()
    for (const name of names) {
      const candidate = path.join(base, name, leaf)
      try {
        if (fs.statSync(candidate).isFile()) return candidate
      } catch {
        // 不是目录、没这个文件、或没权限，继续下一个
      }
    }
  } catch {
    // 目录不存在就是没有，继续下一个候选
  }
  return null
}

function pythonCandidates() {
  const home = process.env.USERPROFILE || process.env.HOME || ''
  const localAppData = process.env.LOCALAPPDATA || ''
  const list = []
  const push = (cmd, args = []) => {
    if (cmd && !list.some((c) => c.cmd === cmd && c.args.join(' ') === args.join(' '))) {
      list.push({ cmd, args })
    }
  }

  // 1. 用户显式指定优先——装在奇怪位置的人不该被我们猜错。
  push(process.env.AUDIOFLOW_PYTHON)
  // 2. 随包/随项目带的 venv：部署时把 venv 放进 backend 就能完全自洽。
  push(path.join(ROOT, '.venv', 'Scripts', 'python.exe'))
  push(path.join(ROOT, '.venv', 'bin', 'python'))
  // 3. 开发机的项目 venv（源码树里 ROOT 就是项目根，这条是给 `npm run desktop` 用的）。
  push(path.resolve(__dirname, '..', '..', '.venv', 'Scripts', 'python.exe'))
  // 4. 这台机器上已知的安装位置（含 WorkBuddy 自带的解释器）。
  push(latestChild(path.join(home, '.workbuddy', 'binaries', 'python', 'versions'), 'python.exe'))
  push(latestChild(path.join(localAppData, 'Programs', 'Python'), 'python.exe'))
  push(latestChild('C:\\', 'python.exe'))
  // 5. 最后才靠 PATH。WindowsApps 里的 python.exe 是商店别名，能跑就说明真装了。
  push('python')
  push('py', ['-3'])
  push('python3')
  return list
}

function canRun(cmd, args) {
  try {
    const result = spawnSync(cmd, [...args, '-c', 'import sys'], {
      timeout: 8000,
      windowsHide: true,
    })
    if (result.error) return false
    return result.status === 0
  } catch {
    return false
  }
}

/** 返回 { cmd, args }。找不到就抛——绝不假装"没有 Python 也能跑"。 */
function resolvePython() {
  const tried = []
  for (const candidate of pythonCandidates()) {
    if (canRun(candidate.cmd, candidate.args)) {
      log(`用这个 Python：${candidate.cmd} ${candidate.args.join(' ')}`.trim())
      return candidate
    }
    tried.push(candidate.cmd)
  }
  log(`所有 Python 候选都不可用：${tried.join(' | ')}`)
  throw new Error(
    '找不到可用的 Python。\n\n' +
      '请装 Python 3.11+，或在启动前设置环境变量 AUDIOFLOW_PYTHON 指向 python.exe。\n' +
      '已经装过但没装依赖的话，指向的那个解释器要能执行：\n' +
      '    pip install -r resources\\backend\\requirements.txt',
  )
}

/** 依赖缺失时给准确的一句话，而不是让它起不来再猜。 */
function missingDeps(python) {
  const probe = 'import fastapi, uvicorn, pydantic, numpy, soundfile'
  const result = spawnSync(python.cmd, [...python.args, '-c', probe], {
    timeout: 30_000,
    windowsHide: true,
  })
  if (result.status === 0) return null
  const detail = (result.stderr || '').toString('utf8').trim().split(/\r?\n/).pop()
  return detail || `探测依赖失败（code ${result.status}）`
}

async function startBackend() {
  backendPort = await freePort()
  const python = resolvePython()
  const missing = missingDeps(python)
  if (missing) {
    throw new Error(
      `这个 Python 缺依赖：${missing}\n\n` +
        `解释器：${python.cmd}\n` +
        `装上再试：\n    "\\"${python.cmd}\\" -m pip install -r requirements.txt"\n` +
        '（requirements.txt 在安装目录的 resources\\backend 下）',
    )
  }
  log(`startBackend: python=${python.cmd} cwd=${ROOT} port=${backendPort}`)
  const args = [
    '-m', 'uvicorn', 'interface.api:app',
    '--host', '127.0.0.1',
    '--port', String(backendPort),
    // 桌面壳不需要重载；开着它反而会多一个监视进程，退出时更难收干净。
  ]

  const child = spawn(python.cmd, [...python.args, ...args], {
    cwd: ROOT,
    env: {
      ...process.env,
      // Windows 控制台默认 GBK，中文日志会直接让子进程崩在 print 上。
      PYTHONIOENCODING: 'utf-8',
      PYTHONUNBUFFERED: '1',
      // 让后端自己盯着我们：主进程被任务管理器强杀时，窗口没了但子进程会活下来，
      // 占着几百 MB 显存级内存不该靠人手动清。
      AUDIOFLOW_PARENT_PID: String(process.pid),
      // 装到 Program Files 之后程序目录是只读的：歌曲项目、渲染产物
      // 一律写到用户数据目录，否则第一次跑就 PermissionError。
      ...(PACKAGED
        ? { AUDIOFLOW_DATA_DIR: path.join(app.getPath('userData'), 'data') }
        : {}),
    },
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  })

  child.stdout.on('data', collect)
  child.stderr.on('data', collect)
  child.on('error', (err) => {
    collect(`spawn 失败：${err.message}`)
    log(`spawn 失败：${err.message}`)
  })
  child.on('exit', (code, signal) => {
    log(`后端进程退出 code=${code} signal=${signal}`)
  })

  backend = child
  return child
}

/** 等后端真能应答。只看"进程还没死"不够——uvicorn 可能起来了但 import 崩了。 */
async function waitForBackend(child) {
  const url = `http://127.0.0.1:${backendPort}/api/health`
  const deadline = Date.now() + HEALTH_TIMEOUT_MS
  while (Date.now() < deadline) {
    if (child.exitCode !== null || child.signalCode) {
      throw new Error(
        `后端进程已退出（code ${child.exitCode ?? child.signalCode}）。\n\n${tailLog()}`,
      )
    }
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(1500) })
      if (response.ok) return
    } catch {
      // 还没起来，继续等
    }
    await new Promise((resolve) => setTimeout(resolve, HEALTH_POLL_MS))
  }
  throw new Error(`等了 ${HEALTH_TIMEOUT_MS / 1000}s，后端仍未就绪。\n\n${tailLog()}`)
}

function stopBackend() {
  if (!backend || backend.killed) return
  backend.killed = true
  try {
    backend.kill()
  } catch {
    // 已经死了就算了
  }
  backend = null
}

function readWindowState() {
  const clamp = (value, low, high) => Math.min(Math.max(value, low), high)
  try {
    const raw = JSON.parse(fs.readFileSync(STATE_FILE(), 'utf8'))
    if (
      Number.isFinite(raw.width) && Number.isFinite(raw.height)
      && Number.isFinite(raw.x) && Number.isFinite(raw.y)
    ) {
      // 记住的位置可能来自别的显示器/别的分辨率：先按它所在的那块屏夹尺寸，
      // 再把左上角拉回工作区，免得窗口一半在屏外、只剩一条边能拖。
      const area = screen.getDisplayMatching({
        x: Math.round(raw.x),
        y: Math.round(raw.y),
        width: Math.round(raw.width),
        height: Math.round(raw.height),
      }).workArea
      const width = clamp(Math.round(raw.width), Math.min(1080, area.width), area.width)
      const height = clamp(Math.round(raw.height), Math.min(680, area.height), area.height)
      // 旧记录整个落在屏外（换过屏、拔过扩展屏）就当没记过，回到居中。
      const onScreen = (
        raw.x + raw.width > area.x + 80
        && raw.x < area.x + area.width - 80
        && raw.y + raw.height > area.y + 40
        && raw.y < area.y + area.height - 40
      )
      if (onScreen) {
        return {
          width,
          height,
          x: clamp(Math.round(raw.x), area.x, area.x + area.width - width),
          y: clamp(Math.round(raw.y), area.y, area.y + area.height - height),
        }
      }
    }
  } catch {
    // 第一次启动没有这个文件，正常
  }
  // 默认不铺满：窗口开太大反而要先把别的程序挤走。取工作区的 ~78%，
  // 上下留出任务栏与边距，对话区在这个宽度下仍然完整；位置明确居中。
  const area = screen.getPrimaryDisplay().workArea
  const width = Math.min(Math.round(Math.min(Math.max(area.width * 0.78, 1100), 1360)), area.width)
  const height = Math.min(Math.round(Math.min(Math.max(area.height * 0.8, 700), 900)), area.height)
  return {
    width,
    height,
    x: Math.round(area.x + (area.width - width) / 2),
    y: Math.round(area.y + (area.height - height) / 2),
  }
}

let saveTimer = null
function rememberWindowState(win) {
  clearTimeout(saveTimer)
  saveTimer = setTimeout(() => {
    if (!win || win.isDestroyed() || win.isMinimized()) return
    const bounds = win.getNormalBounds()
    try {
      fs.mkdirSync(path.dirname(STATE_FILE()), { recursive: true })
      fs.writeFileSync(STATE_FILE(), JSON.stringify(bounds), 'utf8')
    } catch {
      // 记不住尺寸不影响用
    }
  }, 400)
}

function createWindow(url) {
  const state = readWindowState()
  const win = new BrowserWindow({
    // 和左上角品牌标同一个图标：Windows 任务栏、Alt+Tab 都读窗口 icon。
    // 不设的话任务栏会用 electron.exe 自带的原子图标（跟应用无关）。
    // 这里只认项目自己的 ico（trayIconFile 同步版），不回退到 exe 图标，
    // 否则又变回那个跟 AudioFlow 无关的原子标。
    icon: trayIconFile() ?? undefined,
    width: state.width,
    height: state.height,
    x: state.x,
    y: state.y,
    minWidth: 1080,
    minHeight: 680,
    // 无边框：原型标题栏自带最小化/最大化/关闭，去掉系统那层会变成双标题。
    frame: false,
    backgroundColor: '#F6F7FB',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  win.once('ready-to-show', () => win.show())
  win.on('resize', () => rememberWindowState(win))
  win.on('move', () => rememberWindowState(win))

  const pushMaximized = () => {
    if (!win.isDestroyed()) win.webContents.send('window:maximized', win.isMaximized())
  }
  win.on('maximize', pushMaximized)
  win.on('unmaximize', pushMaximized)

  // 站内不开新窗口；真外链交给系统浏览器。
  win.webContents.setWindowOpenHandler(({ url: target }) => {
    if (/^https?:/.test(target)) shell.openExternal(target)
    return { action: 'deny' }
  })

  // 拖文件进来时 Chromium 的默认动作是"导航到这个文件"：整个界面会变成
  // 一段音频/一张图的查看器，看起来像应用崩了。只允许留在自己的地址上。
  win.webContents.on('will-navigate', (event, target) => {
    if (target === url || target.startsWith(url)) return
    event.preventDefault()
    log(`拦下一次站外导航：${target.slice(0, 120)}`)
  })

  // 关窗 ≠ 退出。有托盘就收进去，没托盘就照旧退出（不然窗口没了程序还在后台）。
  win.on('close', (event) => {
    if (quitting || !tray) return
    event.preventDefault()
    hideToTray()
  })

  win.on('closed', () => {
    mainWindow = null
  })

  // 改完前端重新构建后按 F5 / Ctrl+R 刷新界面即可，不重启后端——正在跑的渲染不会被掐断。
  win.webContents.on('before-input-event', (event, input) => {
    const key = String(input.key || '').toLowerCase()
    const isReload = input.key === 'F5' || (input.control && !input.shift && !input.alt && key === 'r')
    if (input.type === 'keyDown' && isReload) {
      event.preventDefault()
      win.webContents.reload()
    }
  })

  win.loadURL(url)
  mainWindow = win
  return win
}

function registerIpc() {
  const target = () => BrowserWindow.getFocusedWindow() ?? mainWindow
  ipcMain.on('window:minimize', () => target()?.minimize())
  ipcMain.on('window:toggle-maximize', () => {
    const win = target()
    if (!win) return
    if (win.isMaximized()) win.unmaximize()
    else win.maximize()
  })
  ipcMain.on('window:close', () => target()?.close())
  // 渲染层报运行状态。托盘的提示、退出前的确认、菜单第一行都靠它——
  // 主进程自己不知道"现在是不是在跑"，它只拉起了一个 uvicorn。
  ipcMain.on('app:status', (_event, payload) => {
    if (!payload || typeof payload !== 'object') return
    const state = String(payload.state ?? 'idle')
    const label = String(payload.label ?? '').slice(0, 80)
    if (state === trayStatus.state && label === trayStatus.label) return
    trayStatus = { state, label: label || '待命' }
    log(`状态：${state} · ${trayStatus.label}`)
    updateTray()
  })
  ipcMain.handle('window:is-maximized', () => !!target()?.isMaximized())
}

async function boot() {
  // 开发时把 vite 的开发服务地址塞进来（AUDIOFLOW_DEV_SERVER=http://localhost:5199），
  // 那时后端起不起由开发者自己决定，壳不代管。
  const devServer = process.env.AUDIOFLOW_DEV_SERVER
  log(`boot: devServer=${devServer ?? 'none'} dist=${fs.existsSync(DIST_INDEX)}`)

  if (devServer) {
    await createTray()
    createWindow(devServer)
    return
  }

  if (!fs.existsSync(DIST_INDEX)) {
    dialog.showErrorBox(
      '前端还没构建',
      `找不到 ${DIST_INDEX}\n\n先跑：\n    cd desktop\n    npm run build\n\n` +
        '或者用开发模式（热更新）：\n    set AUDIOFLOW_DEV_SERVER=http://localhost:5199',
    )
    app.quit()
    return
  }

  let child
  try {
    child = await startBackend()
  } catch (error) {
    log(`后端启动失败：${error.message}`)
    dialog.showErrorBox('起不来后端', `无法启动后端：\n\n${error.message}`)
    app.quit()
    return
  }

  try {
    await waitForBackend(child)
  } catch (error) {
    stopBackend()
    dialog.showErrorBox('后端没起来', error.message)
    app.quit()
    return
  }

  // 后端起来之后再挂一个监听：跑到一半死掉时，窗口还开着就会一片"请求失败"，
  // 得让人知道是后端没了，而不是界面坏了。
  child.on('exit', (code) => {
    if (quitting) return
    const text = `后端进程退出了（code ${code}）。\n\n${tailLog()}`
    if (mainWindow) {
      // 窗口可能正收在托盘里：先把它拿出来，否则弹了个框人却找不到窗口。
      mainWindow.show()
      mainWindow.focus()
      dialog.showErrorBox('后端掉线', text)
      mainWindow.close()
    }
    if (tray && !tray.isDestroyed()) {
      trayStatus = { state: 'error', label: '后端掉线了' }
      updateTray()
    }
  })

  log(`后端就绪：http://127.0.0.1:${backendPort}/`)
  await createTray()
  createWindow(`http://127.0.0.1:${backendPort}/`)
}

const gotLock = app.requestSingleInstanceLock()
log(`启动：packaged=${app.isPackaged} electron=${process.versions.electron} lock=${gotLock} root=${ROOT}`)
if (!gotLock) {
  // 已经有一份在跑：把那一份叫到前面来，别开第二个（会多拉一个 Python 进程）。
  log('单实例锁没拿到：已有实例在跑，本进程退出')
  app.quit()
} else {
  app.on('second-instance', () => {
    if (!mainWindow) return
    showMainWindow()
  })

  app.setAppUserModelId('com.audioflow.desktop')

  app.whenReady().then(() => {
    registerIpc()
    boot()
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) boot()
    })
  })

  app.on('before-quit', () => {
    quitting = true
    stopBackend()
  })

  app.on('window-all-closed', () => {
    // 托盘还在就说明"关掉窗口"不是"退出程序"：托盘菜单是唯一的退出入口。
    // 这里更不能顺手停后端——那会留下一个活的托盘配一个死的后端。
    if (tray) return
    stopBackend()
    app.quit()
  })

  // 主进程自己崩了也得把子进程收掉（否则留下一份占内存的 uvicorn）。
  for (const signal of ['SIGINT', 'SIGTERM']) {
    process.on(signal, () => {
      stopBackend()
      app.quit()
    })
  }
  process.on('exit', stopBackend)
}
