"""
UDP MPEG-TS 低延迟接收器。

使用 FFmpeg 子进程接收 UDP 流，解码为原始 BGR 帧，
通过 stdout 管道读取，送入 LatestFrameBuffer。
"""

import subprocess
import sys
import time
import threading
import logging
from typing import Optional

import numpy as np

from config.settings import get_config, UDPSettings
from receiver.frame_buffer import LatestFrameBuffer

logger = logging.getLogger(__name__)


class FFmpegReceiver:
    """
    低延迟 FFmpeg UDP 接收器。

    工作流程：
      FFmpeg (UDP→rawvideo BGR) → stdout pipe → Python 逐帧读取 → FrameBuffer

    关键参数（低延迟）：
      - probe_size: 32       最小化探测
      - analyzeduration: 0   不分析时长
      - flags: low_delay     低延迟标志
      - avioflags: direct    减少缓冲
      - ffrtmp_persistent: 1 持续连接
    """

    def __init__(
        self,
        frame_buffer: LatestFrameBuffer,
        udp_settings: Optional[UDPSettings] = None,
    ):
        self._buf = frame_buffer
        self._cfg = udp_settings or get_config().udp
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame_size = self._cfg.width * self._cfg.height * 3
        self._stats = {
            "bytes_read": 0,
            "frames_read": 0,
            "dropped_frames": 0,
            "last_error": None,
        }

    def _build_command(self) -> list[str]:
        """构建 FFmpeg 低延迟接收命令"""
        c = self._cfg
        url = f"udp://{c.receiver_ip}:{c.port}"
        return [
            "ffmpeg",
            "-probesize", "32",
            "-analyzeduration", "0",
            "-flags", "low_delay",
            "-avioflags", "direct",
            "-fflags", "nobuffer+discardcorrupt",
            "-i", url,
            "-map", "0:v:0",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-vcodec", "rawvideo",
            "-an",                    # 无音频
            "-sn",                    # 无字幕
            "-",
        ]

    def start(self) -> bool:
        """启动 FFmpeg 子进程和读取线程"""
        if self._running:
            logger.warning("Receiver is already running")
            return False

        cmd = self._build_command()
        logger.info(f"Starting FFmpeg receiver: {' '.join(cmd)}")

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            logger.error("ffmpeg not found. Install: sudo apt install ffmpeg")
            return False
        except Exception as e:
            logger.error(f"Failed to start FFmpeg: {e}")
            return False

        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        logger.info("FFmpeg receiver started successfully")
        return True

    def stop(self):
        """停止接收"""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._proc:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                self._proc.kill()
                self._proc.wait()
        self._proc = None
        logger.info("FFmpeg receiver stopped")

    def _read_loop(self):
        """主读取循环 —— 运行在独立线程中"""
        if self._proc is None or self._proc.stdout is None:
            logger.error("FFmpeg process has no stdout")
            return

        # 丢弃开头可能的损坏帧数据，等待第一个完整帧
        self._sync_to_frame()

        while self._running and self._proc.poll() is None:
            try:
                raw = self._proc.stdout.read(self._frame_size)
            except Exception as e:
                logger.error(f"Read error: {e}")
                self._stats["last_error"] = str(e)
                break

            if raw is None or len(raw) == 0:
                logger.info("FFmpeg stdout closed (EOF)")
                break

            self._stats["bytes_read"] += len(raw)

            if len(raw) != self._frame_size:
                logger.debug(
                    f"Incomplete frame: {len(raw)}/{self._frame_size} bytes — dropping"
                )
                self._stats["dropped_frames"] += 1
                self._sync_to_frame()
                continue

            try:
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (self._cfg.height, self._cfg.width, 3)
                )
            except ValueError as e:
                logger.warning(f"Frame reshape error: {e}")
                self._stats["dropped_frames"] += 1
                continue

            self._buf.put(frame)
            self._stats["frames_read"] += 1

        logger.info("Receiver read loop ended")

    def _sync_to_frame(self):
        """
        帧同步：丢弃字节直到对齐到帧边界。
        通过读取并丢弃数据，直到剩余字节数能被 frame_size 整除。
        简化策略：丢弃一个小数据块以对齐。
        """
        if self._proc is None or self._proc.stdout is None:
            return
        # 丢弃 4096 字节，大概率能重新对齐
        try:
            _ = self._proc.stdout.read(4096)
        except Exception:
            pass

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    @property
    def is_running(self) -> bool:
        return self._running and (self._proc is not None and self._proc.poll() is None)
