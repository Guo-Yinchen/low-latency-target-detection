"""
FrameStore —— 只保留最新帧，不积压旧帧。

线程安全。新帧直接覆盖旧帧，读取者总是拿到最新一帧。
不使用队列 —— 这就是低延迟的关键。

关键指标:
  - frame_age_ms: 帧从接收到被读取的延迟（必须稳定，不能持续升高）
  - dropped_frames: 推理期间被跳过的帧数（正常情况 >0）
"""

import time
import threading
from typing import Optional, Tuple

import numpy as np


class FrameStore:
    """
    单帧存储 —— 容量永远为 1。

    典型用法:
        store = FrameStore()
        # 接收线程
        store.put(frame)
        # 推理线程
        frame, age_ms = store.get_with_age()
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._timestamp: float = 0.0         # 帧写入时间 (monotonic)
        self._seq: int = 0                   # 帧序号
        self._total_received: int = 0        # 累计接收帧数
        self._total_read: int = 0            # 累计读取帧数
        self._dropped: int = 0               # 推理时跳过的帧（旧帧被覆盖）

    # ------------------------------------------------------------------
    # 写入（接收线程）
    # ------------------------------------------------------------------

    def put(self, frame: np.ndarray) -> None:
        """
        存入新帧。直接覆盖旧帧。

        Args:
            frame: BGR numpy (H, W, 3), uint8
        """
        with self._lock:
            # 如果旧帧还未被读取，计入丢帧
            if self._frame is not None and self._seq > self._total_read:
                self._dropped += 1
            self._frame = frame.copy()
            self._timestamp = time.monotonic()
            self._seq += 1
            self._total_received += 1

    # ------------------------------------------------------------------
    # 读取（推理线程）
    # ------------------------------------------------------------------

    def get(self) -> Optional[np.ndarray]:
        """
        获取最新帧（返回副本）。

        Returns:
            numpy array 或 None（尚无帧时）
        """
        with self._lock:
            if self._frame is None:
                return None
            self._total_read = self._seq
            return self._frame.copy()

    def get_with_age(self) -> Tuple[Optional[np.ndarray], float]:
        """
        获取最新帧及其年龄。

        Returns:
            (frame, frame_age_ms) 或 (None, 0.0)
            frame_age_ms: 此帧从写入到被读取经过的毫秒数
        """
        with self._lock:
            if self._frame is None:
                return None, 0.0
            age_ms = (time.monotonic() - self._timestamp) * 1000.0
            self._total_read = self._seq
            return self._frame.copy(), age_ms

    def get_with_meta(self) -> Tuple[Optional[np.ndarray], float, int, float]:
        """
        获取最新帧及完整元数据。

        Returns:
            (frame, timestamp, seq, frame_age_ms)
        """
        with self._lock:
            if self._frame is None:
                return None, 0.0, 0, 0.0
            age_ms = (time.monotonic() - self._timestamp) * 1000.0
            self._total_read = self._seq
            return self._frame.copy(), self._timestamp, self._seq, age_ms

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def has_frame(self) -> bool:
        with self._lock:
            return self._frame is not None

    @property
    def frame_age_ms(self) -> float:
        """当前最新帧的年龄（毫秒），若无帧返回 -1"""
        with self._lock:
            if self._frame is None:
                return -1.0
            return (time.monotonic() - self._timestamp) * 1000.0

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def total(self) -> int:
        with self._lock:
            return self._total_received

    @property
    def stats(self) -> dict:
        with self._lock:
            age_ms = (
                (time.monotonic() - self._timestamp) * 1000.0
                if self._frame is not None else -1.0
            )
            return {
                "has_frame": self._frame is not None,
                "seq": self._seq,
                "total_received": self._total_received,
                "total_read": self._total_read,
                "dropped_in_buffer": self._dropped,
                "frame_age_ms": round(age_ms, 2),
                "frame_shape": self._frame.shape if self._frame is not None else None,
            }

    def clear(self):
        with self._lock:
            self._frame = None
            self._timestamp = 0.0
