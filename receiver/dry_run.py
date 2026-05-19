"""
Dry Run 输出模块 —— v1 版本仅打印 move_x/move_y，不执行任何真实 HID 控制。

未来可替换为真实 HID 输出（如 USB HID 鼠标模拟），但默认此模块
不包含任何真实鼠标控制代码。
"""

import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)


class DryRunOutput:
    """
    Dry Run HID 输出。

    行为：
      - 打印 [DRY_RUN] move_x=..., move_y=... 到控制台
      - 统计输出次数
      - 可选限制输出频率（避免刷屏）
    """

    def __init__(self, print_interval: float = 0.1):
        """
        Args:
            print_interval: 最小打印间隔（秒），避免刷屏
        """
        self._print_interval = print_interval
        self._last_print_time: float = 0.0
        self._output_count: int = 0
        self._last_move_x: float = 0.0
        self._last_move_y: float = 0.0
        self._has_target: bool = False

    def output(
        self,
        move_x: float,
        move_y: float,
        has_target: bool = False,
        target_info: Optional[str] = None,
    ):
        """
        输出移动指令（dry run: 仅打印）。

        Args:
            move_x: X 方向移动量
            move_y: Y 方向移动量
            has_target: 是否检测到目标
            target_info: 可选的额外目标信息
        """
        self._output_count += 1
        self._last_move_x = move_x
        self._last_move_y = move_y
        self._has_target = has_target

        now = time.monotonic()
        if now - self._last_print_time < self._print_interval:
            return
        self._last_print_time = now

        status = "🎯 TARGET" if has_target else "🔍 NO_TARGET"
        info = f" | {target_info}" if target_info else ""
        logger.info(
            f"[DRY_RUN] {status} | "
            f"move_x={move_x:+.4f} | move_y={move_y:+.4f} | "
            f"count={self._output_count}{info}"
        )

    def emergency_stop(self):
        """紧急停止（dry run 中无实际操作）"""
        logger.warning("[DRY_RUN] EMERGENCY STOP (no-op in dry_run mode)")

    @property
    def stats(self) -> dict:
        return {
            "output_count": self._output_count,
            "last_move_x": round(self._last_move_x, 4),
            "last_move_y": round(self._last_move_y, 4),
            "has_target": self._has_target,
        }
