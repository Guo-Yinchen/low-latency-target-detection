"""
极限低延迟 OBS UDP MJPEG/mpjpeg 接收器。

通过 FFmpeg subprocess 接收 OBS 推流（MJPEG 容器 via UDP），
输出 raw BGR 帧到 stdout pipe。不积压旧帧，永远只保留最新帧。

关键低延迟参数:
  - nobuffer / low_delay             传输层零缓冲
  - analyzeduration=0 / probesize=32 最小化解码探测
  - fifo_size=1000000                接收缓冲 1MB
  - overrun_nonfatal=1               缓冲区溢出不崩溃
  - 接收线程与推理线程分离，只取最新帧
  - 队列长度=1，旧帧直接丢弃

输入格式: OBS 推流 mpjpeg (MIME multipart JPEG) via UDP
输出格式: raw bgr24 via stdout pipe
"""

import subprocess
import sys
import time
import threading
import logging
from typing import Optional, Tuple

import numpy as np

from config.settings import get_config, StreamSettings
from backend.video.frame_store import FrameStore

logger = logging.getLogger(__name__)


class UDPReceiver:
    """
    OBS → UDP MJPEG → FFmpeg 极限低延迟 → raw BGR → FrameStore。

    用法:
        store = FrameStore()
        recv = UDPReceiver(store)
        recv.start()
        # 推理线程从 store.get() 取帧
    """

    def __init__(
        self,
        frame_store: FrameStore,
        stream_settings: Optional[StreamSettings] = None,
    ):
        self._store = frame_store
        self._cfg = stream_settings or get_config().stream

        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._connected = False

        # 输出帧尺寸
        self._out_width = self._cfg.output_width
        self._out_height = self._cfg.output_height
        self._frame_bytes = self._out_width * self._out_height * 3

        # 统计
        self._stats_lock = threading.Lock()
        self._frames_read = 0
        self._frames_dropped = 0
        self._bytes_read = 0
        self._last_frame_ts: float = 0.0
        self._last_error: Optional[str] = None
        self._reconnect_count: int = 0
        self._fps_recent: list = []          # 最近 N 帧时间戳

    # ------------------------------------------------------------------
    # FFmpeg 命令构建
    # ------------------------------------------------------------------

    def _build_command(self) -> list[str]:
        """
        构建极限低延迟 FFmpeg MJPEG UDP 接收命令。

        OBS 推流: mpjpeg 容器 + mjpeg 编码 via UDP
        接收端: 直接解 MJPEG → raw bgr24

        参数说明:
          -f mjpeg                 : MJPEG 解复用器（按JPEG SOI标记分帧，
                                     比mpjpeg更稳健，不依赖MIME边界）
          -fflags nobuffer         : 不缓冲输入
          -flags low_delay         : 全局低延迟
          -avioflags direct        : 直通 IO
          -probesize 32            : 最小探测数据量
          -analyzeduration 0       : 不分析时长
          -timeout 5000000         : UDP超时5秒（防止无限挂起）
          -pix_fmt bgr24           : 直接输出 BGR（OpenCV 原生格式）
          pipe:1                   : stdout 输出

        注意：使用 -f mjpeg 而非 -f mpjpeg：
          - mjpeg按JPEG SOI(0xFFD8)/EOI(0xFFD9)标记分帧
          - UDP分片可能导致MIME边界断裂，mjpeg方式更稳健
          - OBS mpjpeg容器输出中内嵌的JPEG可被正确识别
        """
        c = self._cfg
        # 解析 URL 或直接用 stream_url
        url = c.stream_url
        if not url.startswith("udp://"):
            url = f"udp://{url}"

        # 确保URL包含必要的UDP选项
        if "?" not in url:
            url += f"?fifo_size={c.fifo_size}&buffer_size=4194304&overrun_nonfatal=1&timeout=5000000"
        else:
            if "buffer_size=" not in url:
                url += "&buffer_size=4194304"
            if "timeout=" not in url:
                url += "&timeout=5000000"

        return [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "warning",
            "-fflags", "nobuffer+discardcorrupt",
            "-flags", "low_delay",
            "-avioflags", "direct",
            "-probesize", str(c.probesize),
            "-analyzeduration", str(c.analyzeduration),
            "-f", c.input_format,
            "-c:v", "mjpeg",              # 显式指定MJPEG解码器
            "-i", url,
            "-an",                           # 无音频
            "-sn",                           # 无字幕
            # 注意：不加 fps/vf 滤镜！
            # MJPEG 每帧独立，不需要帧率转换。
            # FrameStore（容量=1）天然处理旧帧丢弃。
            "-pix_fmt", c.output_pix_fmt,
            "-f", "rawvideo",
            "pipe:1",
        ]

    # ------------------------------------------------------------------
    # 启动 / 停止
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """启动 FFmpeg 子进程和读取线程"""
        if self._running:
            logger.warning("UDPReceiver already running")
            return False

        return self._start_ffmpeg()

    def _start_ffmpeg(self) -> bool:
        """启动 FFmpeg 子进程"""
        cmd = self._build_command()
        logger.info(f"UDPReceiver command: {' '.join(cmd)}")

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,      # 捕获 stderr 用于诊断
                bufsize=0,                   # 无缓冲
            )
        except FileNotFoundError:
            logger.error("ffmpeg not found. Install: sudo apt install ffmpeg")
            return False
        except Exception as e:
            logger.error(f"Failed to start ffmpeg: {e}")
            return False

        self._running = True
        self._connected = True

        # 读取线程
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name="udp-reader")
        self._thread.start()

        # stderr 监控线程
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, daemon=True, name="udp-stderr"
        )
        self._stderr_thread.start()

        logger.info("UDPReceiver started — waiting for OBS MJPEG stream on "
                     f"{self._cfg.stream_url}")
        logger.info(f"  Input format: {self._cfg.input_format}, "
                     f"Output: {self._out_width}x{self._out_height} {self._cfg.output_pix_fmt}")
        return True

    def stop(self):
        """停止接收"""
        logger.info("UDPReceiver stopping...")
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._proc:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                self._proc.kill()
                self._proc.wait()
        self._proc = None
        self._connected = False
        logger.info("UDPReceiver stopped")

    # ------------------------------------------------------------------
    # 读取循环（独立线程）
    # ------------------------------------------------------------------

    def _read_loop(self):
        """
        主读取循环 —— 运行在独立线程中。

        rawvideo 管道天然帧对齐：ffmpeg 每次 write() 完整一帧，
        但 OS 管道 read(N) 可能返回少于 N 字节。
        使用 read_exact 循环读取直到凑齐完整帧。
        """
        if self._proc is None or self._proc.stdout is None:
            logger.error("FFmpeg process has no stdout")
            return

        logger.info(
            "Read loop started, expecting %d bytes/frame (%dx%d bgr24)",
            self._frame_bytes, self._out_width, self._out_height,
        )

        while self._running:
            # 检查 FFmpeg 是否还活着
            if self._proc.poll() is not None:
                exit_code = self._proc.returncode
                logger.warning(
                    "FFmpeg exited with code %d — attempting reconnect...",
                    exit_code,
                )
                self._connected = False
                if self._cfg.reconnect:
                    self._attempt_reconnect()
                else:
                    break
                continue

            # 循环读取直到凑齐完整一帧
            try:
                raw = self._read_exact(self._proc.stdout, self._frame_bytes)
            except Exception as e:
                logger.error("stdout read error: %s", e)
                self._last_error = str(e)
                self._connected = False
                if self._cfg.reconnect:
                    self._attempt_reconnect()
                else:
                    break
                continue

            if raw is None:
                logger.warning(
                    "FFmpeg stdout closed (EOF) — attempting reconnect..."
                )
                self._connected = False
                if self._cfg.reconnect:
                    self._attempt_reconnect()
                else:
                    break
                continue

            with self._stats_lock:
                self._bytes_read += len(raw)

            # 解析帧
            try:
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(
                    (self._out_height, self._out_width, 3)
                )
            except ValueError as e:
                logger.error("Frame reshape error: %s", e)
                with self._stats_lock:
                    self._frames_dropped += 1
                continue

            # 写入帧存储（覆盖旧帧）
            self._store.put(frame)

            now = time.monotonic()
            with self._stats_lock:
                self._frames_read += 1
                self._last_frame_ts = now
                self._fps_recent.append(now)
                if len(self._fps_recent) > 120:
                    self._fps_recent = self._fps_recent[-120:]

        logger.info("UDPReceiver read loop ended")

    @staticmethod
    def _read_exact(pipe, n: int) -> Optional[bytes]:
        """
        从管道精确读取 n 字节。

        OS 管道 read() 可能返回少于请求的字节数。
        此方法循环读取直到凑齐 n 字节或 EOF。
        """
        chunks = []
        remaining = n
        while remaining > 0:
            try:
                chunk = pipe.read(remaining)
            except Exception:
                raise
            if chunk is None or len(chunk) == 0:
                # EOF before full frame
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _stderr_loop(self):
        """读取 FFmpeg stderr 用于诊断 —— 错误/警告级别可见"""
        if self._proc is None or self._proc.stderr is None:
            return
        try:
            for line in self._proc.stderr:
                if not self._running:
                    break
                line_str = line.decode("utf-8", errors="replace").strip()
                if not line_str:
                    continue
                # 按严重程度分级记录
                lower = line_str.lower()
                if any(kw in lower for kw in ("error", "failed", "cannot", "invalid",
                                               "no such", "connection refused",
                                               "protocol not found", "unknown")):
                    logger.error(f"[ffmpeg] {line_str}")
                elif any(kw in lower for kw in ("warning", "timeout", "miss")):
                    logger.warning(f"[ffmpeg] {line_str}")
                else:
                    logger.info(f"[ffmpeg] {line_str}")
        except Exception:
            pass

    def _attempt_reconnect(self):
        """尝试重连 FFmpeg"""
        self._reconnect_count += 1
        max_attempts = self._cfg.max_reconnect_attempts
        if max_attempts > 0 and self._reconnect_count > max_attempts:
            logger.error(f"Max reconnect attempts ({max_attempts}) reached. Giving up.")
            self._running = False
            return

        logger.info(
            f"Reconnecting in {self._cfg.reconnect_delay_sec}s "
            f"(attempt {self._reconnect_count}"
            f"{'/' + str(max_attempts) if max_attempts > 0 else ''})..."
        )

        # 清理旧进程
        if self._proc:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

        time.sleep(self._cfg.reconnect_delay_sec)

        if self._running:
            self._start_ffmpeg()

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_connected(self) -> bool:
        return self._connected and self._proc is not None and self._proc.poll() is None

    @property
    def stats(self) -> dict:
        """返回接收统计"""
        with self._stats_lock:
            # 计算接收 FPS
            recent = self._fps_recent
            if len(recent) >= 2:
                duration = recent[-1] - recent[0]
                receive_fps = (len(recent) - 1) / duration if duration > 0 else 0.0
            else:
                receive_fps = 0.0

            return {
                "frames_read": self._frames_read,
                "frames_dropped": self._frames_dropped,
                "bytes_read_mb": round(self._bytes_read / (1024 * 1024), 2),
                "receive_fps": round(receive_fps, 1),
                "connected": self.is_connected,
                "last_frame_ts": self._last_frame_ts,
                "reconnect_count": self._reconnect_count,
                "last_error": self._last_error,
            }
