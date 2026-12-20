// anime.js v4 动效：入场、弹出、进度脉冲。全部短促、可打断。
import { animate, stagger } from 'animejs'

/** 气泡入场：从下方浮起 + 轻微回弹，投影同步展开。 */
export function enterUp(el: Element | null | undefined, delay = 0) {
  if (!el) return
  animate(el, {
    opacity: [0, 1],
    translateY: [22, 0],
    duration: 320,
    delay,
    easing: 'out(3)',
  })
}

/** 卡片入场：稍小的缩放弹入。 */
export function popIn(el: Element | null | undefined, delay = 0) {
  if (!el) return
  animate(el, {
    opacity: [0, 1],
    scale: [0.94, 1],
    duration: 280,
    delay,
    easing: 'out(4)',
  })
}

/** 列表入场：逐项上浮。 */
export function enterList(items: Element[] | NodeListOf<Element>) {
  if (!items.length) return
  animate(items, {
    opacity: [0, 1],
    translateY: [14, 0],
    duration: 320,
    delay: stagger(40),
    easing: 'out(3)',
  })
}

/** 歌词行：从下往上逐行亮起，像打字机上纸。 */
export function lyricLines(el: Element | null | undefined) {
  if (!el) return
  const lines = el.querySelectorAll('[data-line]')
  if (!lines.length) {
    popIn(el)
    return
  }
  animate(lines, {
    opacity: [0, 1],
    translateY: [10, 0],
    duration: 300,
    delay: stagger(48),
    easing: 'out(3)',
  })
}

/** 波形条：数据就位后从底部逐根长起来。 */
export function growBars(el: Element | null | undefined) {
  if (!el) return
  const bars = el.querySelectorAll('[data-bar]')
  if (!bars.length) return
  animate(bars, {
    scaleY: [0.08, 1],
    duration: 420,
    delay: stagger(7),
    easing: 'out(3)',
  })
}

/** 播放中：呼吸脉冲。 */
export function pulseGlow(el: Element | null | undefined) {
  if (!el) return
  animate(el, {
    opacity: [0.55, 1],
    duration: 1100,
    loop: true,
    alternate: true,
    easing: 'inOut(2)',
  })
}

/** 出错抖动。 */
export function shake(el: Element | null | undefined) {
  if (!el) return
  animate(el, {
    translateX: [0, -6, 6, -3, 0],
    duration: 360,
    easing: 'inOut(2)',
  })
}

/** 横向滑入。 */
export function sweep(el: Element | null | undefined) {
  if (!el) return
  animate(el, {
    opacity: [0, 1],
    translateX: [-12, 0],
    duration: 200,
    easing: 'out(3)',
  })
}

/** 思考状态：三个小点上下浮动（animejs 驱动的真正动画）。 */
export function thinkingDots(el: Element | null | undefined) {
  if (!el) return
  const dots = el.querySelectorAll('[data-dot]')
  if (!dots.length) return
  animate(dots, {
    translateY: [0, -5, 0],
    duration: 900,
    delay: stagger(120),
    loop: true,
    easing: 'inOut(2)',
  })
}

/** 翻折展开：面板像书页一样从右缘翻开（父容器有 perspective）。 */
export function flipIn(el: HTMLElement | null | undefined, done?: () => void) {
  if (!el) {
    done?.()
    return
  }
  el.style.transformOrigin = 'right center'
  animate(el, {
    rotateY: [55, 0],
    translateX: [90, 0],
    opacity: [0, 1],
    duration: 520,
    easing: 'out(4)',
    onComplete: () => done?.(),
  })
}

/** 翻折收起：面板折回右缘后回调（父级负责卸载）。 */
export function flipOut(el: HTMLElement | null | undefined, done?: () => void) {
  if (!el) {
    done?.()
    return
  }
  el.style.transformOrigin = 'right center'
  animate(el, {
    rotateY: [0, 55],
    translateX: [0, 90],
    opacity: [1, 0],
    duration: 240,
    easing: 'in(4)',
    onComplete: () => done?.(),
  })
}

/** 万能入口的菜单块：各自从入口位置飞到自己的槽位（dataset.sx/sy 记录槽位偏移）。 */
export function burstOut(items: HTMLElement[], done?: () => void) {
  if (!items.length) {
    done?.()
    return
  }
  // 函数值接收的是 animejs 内部 target，类型包未导出；整包断言以贴近运行时签名
  animate(items, {
    translateX: (target: HTMLElement) => [-Number(target.dataset.sx || 0), 0],
    translateY: (target: HTMLElement) => [-Number(target.dataset.sy || 0), 0],
    scale: [0.45, 1],
    opacity: [0, 1],
    duration: 400,
    easing: 'out(3)',
    delay: stagger(46),
    onComplete: () => done?.(),
  } as never)
}

/** 菜单块依次缩回入口位置。 */
export function burstIn(items: HTMLElement[], done?: () => void) {
  if (!items.length) {
    done?.()
    return
  }
  animate(items, {
    translateX: (target: HTMLElement) => [0, -Number(target.dataset.sx || 0)],
    translateY: (target: HTMLElement) => [0, -Number(target.dataset.sy || 0)],
    scale: [1, 0.45],
    opacity: [1, 0],
    duration: 200,
    easing: 'in(3)',
    delay: stagger(26, { from: 'last' }),
    onComplete: () => done?.(),
  } as never)
}

/** 全屏页从万能入口位置膨胀铺满整屏（入口在右下角）。 */
export function expandFull(el: HTMLElement | null | undefined, done?: () => void) {
  if (!el) {
    done?.()
    return
  }
  el.style.transformOrigin = '95% 93%'
  animate(el, {
    scale: [0.06, 1],
    opacity: [0.12, 1],
    duration: 320,
    easing: 'out(4)',
    onComplete: () => done?.(),
  })
}

/** 全屏页缩回万能入口位置后回调。 */
export function shrinkFull(el: HTMLElement | null | undefined, done?: () => void) {
  if (!el) {
    done?.()
    return
  }
  el.style.transformOrigin = '95% 93%'
  animate(el, {
    scale: [1, 0.06],
    opacity: [1, 0],
    duration: 220,
    easing: 'in(4)',
    onComplete: () => done?.(),
  })
}
