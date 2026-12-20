"""DeliveryCheck：交付验收测量（积分响度 / 真峰值 / 削波）。

为什么它必须是一个独立能力，而不是挂在母带报告里：

- 母带报告只能说"我调了多深"，不能回答"这份文件现在合不合格"。
  母带之后还可能被变调、局部重绘、降噪改过——每一次都会让响度与峰值变一遍。
- 交付验收的对象是**最终要发出去的那个文件**。把它的读数存在某个处理步骤的
  报告里，等于让"这次量的是哪一版"取决于执行顺序。

所以它每次都被 observe 拉起来，量 `audio_path` 当前指向的那份文件。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ...domain.loudness import delivery_report
from ...errors import AgentError
from ...events import EventLog
from ...state import AgentState


class DeliveryCheckTool:
    def execute(
        self, state: AgentState, args: dict[str, Any], events: EventLog
    ) -> dict[str, Any]:
        path = state.artifacts.get("audio_path") or args.get("audio_path")
        if not path or not Path(str(path)).is_file():
            raise AgentError(
                "DeliveryCheck 需要真实成品文件，当前状态没有可读的 audio_path。"
                "没有文件就没有交付可验收——不拿上一版的读数顶替。"
            )

        import soundfile as sf

        try:
            data, rate = sf.read(str(path), always_2d=True)
        except Exception as exc:  # noqa: BLE001 - 交给下面的显式错误
            raise AgentError(f"DeliveryCheck 读取失败（{path}）：{exc}") from exc
        if data.size == 0 or rate <= 0:
            raise AgentError(f"DeliveryCheck 输入无效（空音频或非法采样率）：{path}")

        report = delivery_report(data, rate)
        report["audio"] = str(path)
        # 静音 / 短于一个积分块：拿不到响度。这里必须停住，不能把 -inf 或 0
        # 当成读数交出去——`-inf` 会让差距算成无穷大、写进 SSE 与档案后是非法
        # JSON（严格解析器读不了），而 0 LUFS 看起来像一个"很响"的真实读数。
        if not report["measurable"]:
            if report["silent"]:
                reason = (
                    f"成品是数字静音（峰值 {report['sample_peak_dbfs']} dBFS）："
                    "响度与真峰值没有可测对象，不拿 -inf 或 0 冒充读数"
                )
            else:
                reason = (
                    f"成品只有 {report['duration_s']}s，短于积分响度的一个计量块（400ms）："
                    "这一版量不出交付三维，先确认渲染是不是截断了"
                )
            events.emit(
                "agent.tool.unavailable", state.iteration,
                capability="DeliveryCheck", reason=reason,
            )
            return {"_unavailable": "DeliveryCheck", "_reason": reason}

        events.emit(
            "agent.measure", state.iteration, capability="DeliveryCheck",
            provider="dsp-delivery",
            lufs=report["lufs"], true_peak=report["true_peak_dbtp"],
            clip_samples=report["clip_samples"],
            note="量的是最终交付文件本身（不是母带步骤的报告）",
        )
        return {
            "delivery_report": report,
            # 三个键与目标维度同名，由 loop 的分派规则直接进感知报告。
            "loudness_lufs": report["lufs"],
            "true_peak_dbtp": report["true_peak_dbtp"],
            "clip_samples": report["clip_samples"],
        }


def load() -> DeliveryCheckTool:
    return DeliveryCheckTool()
