"""Model selection helper for generation jobs.

本 fork 只加载一个 DiT（XL SFT）。请求里的 ``model`` 字段只做校验：
其它名字一律回落到当前主模型，不再支持第二/第三模型或按请求换模型。
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

ALLOWED_DIT_MODEL = "acestep-v15-xl-sft-bf16"
ALLOWED_DIT_ALIASES = {ALLOWED_DIT_MODEL, "acestep-v15-xl-sft"}


def select_generation_handler(
    *,
    app_state: Any,
    requested_model: Optional[str],
    get_model_name: Callable[[str], str],
    job_id: str,
    log_fn: Callable[[str], None] = print,
) -> Tuple[Any, str]:
    """Resolve the handler/model name for a generation job request."""

    selected_model_name = get_model_name(app_state._config_path)

    if (
        requested_model
        and requested_model != selected_model_name
        and requested_model not in ALLOWED_DIT_ALIASES
    ):
        log_fn(
            f"[API Server] Job {job_id}: Model '{requested_model}' is not "
            f"available; this build only supports XL SFT. Using primary: "
            f"{selected_model_name}"
        )

    return app_state.handler, selected_model_name
