// 全场只有一个声音：谁开始播，谁就接管，上一个自动停。
// 聊天里的试听卡和曲库的播放器是两套独立的播放器（状态、外观、队列各管各的），
// 但声音不能叠在一起——用这张极小的登记表互斥，不共享任何播放状态。
let owner: HTMLAudioElement | null = null

export function claimAudio(element: HTMLAudioElement): void {
  if (owner && owner !== element) {
    try {
      owner.pause()
    } catch {
      // 元素已被替换/销毁时 pause 可能抛，忽略
    }
  }
  owner = element
}

export function releaseAudio(element: HTMLAudioElement): void {
  if (owner === element) owner = null
}
