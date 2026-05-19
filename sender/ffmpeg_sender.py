"""
PC 端 FFmpeg 发送器 —— 采集屏幕 → UDP MPEG-TS 推流。

用法（PC 端）:
    python -m sender.ffmpeg_sender

或直接运行:
    python sender/ffmpeg_sender.py

支持的采集源:
  - 屏幕采集 (x11grab / gdigrab)
  - OBS 虚拟摄像头 (v4l2 / dshow)
  - 静态视频文件（测试用）
"""

import subprocess
import sys
import os
import time
import logging
import argparse
import signal
from typing import Optional

# 确保项目根目录在 Python path 中
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config.settings import get_config, UDPSettings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sender")


class FFmpegSender:
    """
    PC 端屏幕采集 → UDP MPEG-TS 推流。
    """

    def __init__(self, settings: Optional[UDPSettings] = None):
        self._cfg = settings or get_config().udp
        self._proc: Optional[subprocess.Popen] = None

    def build_command_screen(self, display: str = ":0") -> list[str]:
        """
        构建 Linux X11 屏幕采集命令。

        Args:
            display: X11 display 编号
        """
        c = self._cfg
        url = f"udp://{c.sender_ip}:{c.port}"
        return [
            "ffmpeg",
            "-f", "x11grab",
            "-video_size", f"{c.width}x{c.height}",
            "-framerate", str(c.fps),
            "-i", display,
            "-c:v", c.codec,
            "-preset", c.preset,
            "-tune", c.tune,
            "-b:v", c.bitrate,
            "-g", str(c.gop_size),
            "-f", "mpegts",
            "-flush_packets", "1",
            url,
        ]

    def build_command_obs_vcam(self, device: str = "/dev/video0") -> list[str]:
        """
        构建 OBS 虚拟摄像头采集命令（Linux V4L2）。

        Args:
            device: V4L2 设备路径
        """
        c = self._cfg
        url = f"udp://{c.sender_ip}:{c.port}"
        return [
            "ffmpeg",
            "-f", "v4l2",
            "-video_size", f"{c.width}x{c.height}",
            "-framerate", str(c.fps),
            "-i", device,
            "-c:v", c.codec,
            "-preset", c.preset,
            "-tune", c.tune,
            "-b:v", c.bitrate,
            "-g", str(c.gop_size),
            "-f", "mpegts",
            "-flush_packets", "1",
            url,
        ]

    def build_command_test(self, test_source: str = "testsrc") -> list[str]:
        """
        构建 FFmpeg 内置测试源命令。

        Args:
            test_source: testsrc / smptebars / color
        """
        c = self._cfg
        url = f"udp://{c.sender_ip}:{c.port}"
        return [
            "ffmpeg",
            "-f", "lavfi",
            "-i", f"{test_source}=size={c.width}x{c.height}:rate={c.fps}",
            "-c:v", c.codec,
            "-preset", c.preset,
            "-tune", c.tune,
            "-b:v", c.bitrate,
            "-g", str(c.gop_size),
            "-f", "mpegts",
            "-flush_packets", "1",
            url,
        ]

    def start(self, cmd: list[str]) -> bool:
        """启动 FFmpeg 子进程"""
        logger.info(f"Starting sender: {' '.join(cmd)}")
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            logger.info(f"Sender started (pid={self._proc.pid})")
            return True
        except FileNotFoundError:
            logger.error("ffmpeg not found. Install: sudo apt install ffmpeg")
            return False
        except Exception as e:
            logger.error(f"Failed to start sender: {e}")
            return False

    def stop(self):
        """停止发送"""
        if self._proc:
            self._proc.send_signal(signal.SIGINT)
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
            logger.info("Sender stopped")

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def print_stderr(self):
        """打印 FFmpeg stderr（用于调试）"""
        if self._proc and self._proc.stderr:
            line = self._proc.stderr.readline()
            if line:
                logger.info(f"FFmpeg: {line.decode(errors='replace').strip()}")


def main():
    parser = argparse.ArgumentParser(description="FFmpeg UDP MPEG-TS Sender")
    parser.add_argument(
        "--source", choices=["screen", "obs", "test"], default="test",
        help="采集源 (默认: test)"
    )
    parser.add_argument(
        "--display", default=":0",
        help="X11 display (仅 --source=screen)"
    )
    parser.add_argument(
        "--device", default="/dev/video0",
        help="V4L2 设备 (仅 --source=obs)"
    )
    args = parser.parse_args()

    sender = FFmpegSender()
    cfg = get_config().udp

    if args.source == "screen":
        cmd = sender.build_command_screen(display=args.display)
    elif args.source == "obs":
        cmd = sender.build_command_obs_vcam(device=args.device)
    else:
        cmd = sender.build_command_test()

    logger.info(f"Target: udp://{cfg.sender_ip}:{cfg.port}")
    logger.info(f"Resolution: {cfg.width}x{cfg.height} @ {cfg.fps}fps")

    if not sender.start(cmd):
        sys.exit(1)

    # 持续运行直到 Ctrl+C
    try:
        while sender.is_running:
            time.sleep(1.0)
    except KeyboardInterrupt:
        logger.info("Received Ctrl+C, stopping...")
    finally:
        sender.stop()


if __name__ == "__main__":
    main()
