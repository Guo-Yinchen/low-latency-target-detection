#!/usr/bin/env python3
"""
低延迟视觉目标检测系统 —— 主入口。

用法:
    # 接收端（Raspberry Pi 5 + Hailo AI HAT+）
    python main.py

    # 发送端（PC + OBS）
    python main.py --role sender --source obs

    # 测试模式（PC 发送测试画面）
    python main.py --role sender --source test

    # CPU 调试模式（仅 PC）
    python main.py --cpu-debug

    # 仅启动 Web UI（不启动管道）
    python main.py --web-only

环境变量:
    LLTD_DEBUG_LOG_LEVEL=DEBUG    调试日志级别
    LLTD_HAILO_HEF_PATH=...       自定义 HEF 路径
    LLTD_UDP_PORT=5001            自定义端口
"""

import argparse
import sys
import os
import re
import subprocess
import logging
import threading

# 将项目根目录加入 Python path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config.settings import get_config, update_config, Config
from pipeline import Pipeline
from web_ui.app import start_web_ui_thread


def get_wired_ip() -> str:
    """
    获取有线网卡 IPv4 地址。

    优先 eth0，其次 end0/end1（RPi5 常见命名），最后 fallback 到默认路由 IP。
    """
    # 方法 1: 通过 ip 命令获取 eth0/end0
    try:
        result = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"],
            capture_output=True, text=True, timeout=2,
        )
        for line in result.stdout.splitlines():
            # 优先有线接口
            if "eth" in line or "end" in line:
                m = re.search(r"inet\s+([\d.]+)", line)
                if m:
                    return m.group(1)
        # 回退: 任意非 lo 接口
        for line in result.stdout.splitlines():
            if "lo" not in line:
                m = re.search(r"inet\s+([\d.]+)", line)
                if m:
                    return m.group(1)
    except Exception:
        pass

    # 方法 2: hostname -I
    try:
        result = subprocess.run(
            ["hostname", "-I"], capture_output=True, text=True, timeout=2
        )
        ips = result.stdout.strip().split()
        if ips:
            return ips[0]
    except Exception:
        pass

    return "未知"


def configure_logging():
    """配置全局日志"""
    cfg = get_config()
    level = getattr(logging, cfg.debug.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # 降低 Flask 日志级别
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(
        description="低延迟视觉目标检测与参数调试系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                        # RPi5 接收端（默认 Hailo）
  python main.py --role sender          # PC 发送测试画面
  python main.py --role sender --source obs  # PC OBS 采集
  python main.py --cpu-debug            # CPU 调试模式
  python main.py --web-only             # 仅启动 Web UI
        """,
    )
    parser.add_argument(
        "--role", choices=["receiver", "sender"], default="receiver",
        help="运行角色 (默认: receiver)"
    )
    parser.add_argument(
        "--source", choices=["screen", "obs", "test"], default="test",
        help="发送端采集源 (仅 --role=sender 时有效)"
    )
    parser.add_argument(
        "--cpu-debug", action="store_true",
        help="启用 CPU 调试后端（仅 PC，不使用 Hailo）"
    )
    parser.add_argument(
        "--web-only", action="store_true",
        help="仅启动 Web UI，不启动检测管道"
    )
    parser.add_argument(
        "--web-host", default="0.0.0.0",
        help="Web UI 绑定地址 (默认: 0.0.0.0)"
    )
    parser.add_argument(
        "--web-port", type=int, default=8080,
        help="Web UI 绑定端口 (默认: 8080)"
    )
    parser.add_argument(
        "--no-web", action="store_true",
        help="不启动 Web UI"
    )
    parser.add_argument(
        "--hef-path", default=None,
        help="HEF 模型文件路径 (覆盖默认)"
    )
    parser.add_argument(
        "--udp-port", type=int, default=None,
        help="UDP 端口 (覆盖默认 5000)"
    )
    parser.add_argument(
        "--local-test", action="store_true",
        help="本地测试模式：生成测试帧，无需 UDP 和 PC 发送端"
    )
    args = parser.parse_args()

    # 配置
    configure_logging()
    logger = logging.getLogger("main")

    cfg = get_config()
    cfg.role = args.role

    # 命令行参数覆盖
    if args.cpu_debug:
        cfg.debug.use_cpu_backend = True
        logger.info("⚠ CPU debug backend enabled (Hailo NOT used)")
    if args.hef_path:
        cfg.hailo.hef_path = args.hef_path
    if args.udp_port:
        cfg.stream.stream_url = f"udp://0.0.0.0:{args.udp_port}?fifo_size=1000000&overrun_nonfatal=1"

    # 检测有线网卡 IP（尽早获取）
    wired_ip = get_wired_ip()

    logger.info("=" * 60)
    logger.info("  低延迟视觉目标检测系统")
    logger.info("  Low-Latency Target Detection Pipeline")
    logger.info("=" * 60)
    logger.info(f"  Role:      {cfg.role}")
    logger.info(f"  Backend:   {'CPU Debug' if cfg.debug.use_cpu_backend else 'Hailo AI HAT+'}")
    logger.info(f"  Dry Run:   {cfg.dry_run}")
    logger.info(f"  HEF:       {cfg.hailo.hef_path}")
    logger.info(f"  Stream URL:{cfg.stream.stream_url}")
    logger.info(f"  Resolution:{cfg.stream.frame_width}x{cfg.stream.frame_height} @ {cfg.stream.expected_fps}fps")
    logger.info(f"  Codec:     {cfg.stream.source_codec} / {cfg.stream.source_transport}")
    logger.info(f"  Target:    {cfg.target.target_class} (strategy={cfg.target.selection_strategy})")
    logger.info(f"  Web UI:    http://{wired_ip}:{args.web_port}")
    logger.info("=" * 60)

    # ── 发送端模式 ──
    if args.role == "sender":
        from sender.ffmpeg_sender import FFmpegSender
        sender = FFmpegSender()
        if args.source == "screen":
            cmd = sender.build_command_screen()
        elif args.source == "obs":
            cmd = sender.build_command_obs_vcam()
        else:
            cmd = sender.build_command_test()

        logger.info(f"Starting sender ({args.source})...")
        if not sender.start(cmd):
            logger.error("Failed to start sender")
            sys.exit(1)

        # 发送端也可以启动 Web UI 查看状态
        if not args.no_web:
            # 创建一个简化的 pipeline 用于 Web UI
            dummy_pipeline = Pipeline()
            web_thread = start_web_ui_thread(dummy_pipeline)
            logger.info(f"Web UI: http://{args.web_host}:{args.web_port}")

        try:
            import time
            while sender.is_running:
                time.sleep(1.0)
        except KeyboardInterrupt:
            logger.info("Stopping...")
        finally:
            sender.stop()
        return

    # ── Web Only 模式 ──
    if args.web_only:
        logger.info("Web-only mode: starting Web UI without pipeline...")
        dummy_pipeline = Pipeline()
        # 不在 Web-only 模式下初始化 Hailo
        from web_ui.app import run_web_ui
        run_web_ui(dummy_pipeline, host=args.web_host, port=args.web_port)
        return

    # ── 接收端模式（默认）──
    pipeline = Pipeline()


    # 启动 Web UI 线程（非 daemon，防止主线程退出时被杀）
    web_thread = None
    if not args.no_web:
        web_thread = start_web_ui_thread(pipeline, wired_ip=wired_ip)
        logger.info(f"Web UI started at http://{args.web_host}:{args.web_port}")

    # 启动管道（阻塞，直到 Ctrl+C 或错误）
    try:
        pipeline.start(local_test=args.local_test)
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
    finally:
        logger.info("Pipeline exited")

    # 等待 Web UI 线程结束（如果是非 daemon）
    if web_thread and web_thread.is_alive():
        logger.info("Waiting for Web UI thread...")
        web_thread.join(timeout=3.0)

    logger.info("Exiting")


if __name__ == "__main__":
    main()
