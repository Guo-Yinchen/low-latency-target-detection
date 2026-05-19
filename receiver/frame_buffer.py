"""
线程安全的"最新帧"缓冲区。

只保留最新一帧，旧帧直接丢弃 —— 适合低延迟实时推理场景。
读/写线程安全，使用双缓冲 + Lock 实现。
"""

import time
import threading
from typing import Optional, Tuple

import numpy as np


class LatestFrameBuffer:
    """
    只保留最新帧的环形缓冲（容量=1）。

    典型用法：
        buf = LatestFrameBuffer()
        # 接收线程
        buf.put(frame)
        # 推理线程
        frame, ts, count = buf.get()
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._timestamp: float = 0.0
        self._frame_count: int = 0
        self._total_frames: int = 0      # 累计接收帧数

    def put(self, frame: np.ndarray) -> None:
        """
        存入新帧（覆盖旧帧）。
        Args:
            frame: BGR 格式 numpy 数组 (H, W, 3)
        """
        with self._lock:
            # 确保独立拷贝，避免外部修改
            self._frame = frame.copy()
            self._timestamp = time.monotonic()
            self._frame_count += 1
            self._total_frames += 1

    def get(self) -> Tuple[Optional[np.ndarray], float, int]:
        """
        获取最新帧。
        Returns:
            (frame, timestamp, frame_count) 或 (None, 0, 0) 如果尚无帧
        """
        with self._lock:
            if self._frame is None:
                return None, 0.0, 0
            return self._frame.copy(), self._timestamp, self._frame_count

    def get_no_copy(self) -> Tuple[Optional[np.ndarray], float, int]:
        """
        获取最新帧（不加拷贝，调用方不得修改返回的数组）。
        仅用于对延迟极端敏感的场景。
        """
        with self._lock:
            if self._frame is None:
                return None, 0.0, 0
            return self._frame, self._timestamp, self._frame_count

    @property
    def has_frame(self) -> bool:
        """是否有可用帧"""
        with self._lock:
            return self._frame is not None

    @property
    def stats(self) -> dict:
        """返回缓冲统计信息"""
        with self._lock:
            return {
                "has_frame": self._frame is not None,
                "total_received": self._total_frames,
                "last_frame_ts": self._timestamp,
            }

    def clear(self):
        """清空缓冲区"""
        with self._lock:
            self._frame = None
            self._timestamp = 0.0
