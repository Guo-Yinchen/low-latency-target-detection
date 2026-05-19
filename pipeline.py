"""
主管道 —— 串联所有模块的主循环。

架构:
  [接收线程] UDPReceiver → FrameStore (覆盖写入)
  [推理线程] FrameStore.get_with_age() → HailoEngine → Postprocessor
           → TargetSelector (只锁Enemy, 最近中心) → ControlAlgorithm (PID+EMA)
           → DryRunOutput
           → (并行) WebUI 状态推送

关键设计:
  - 接收线程与推理线程完全分离
  - FrameStore 容量=1，旧帧直接丢弃
  - 推理只取最新帧，绝不对旧帧排队
  - 推理慢时宁愿丢帧，不增加延迟
  - frame_age_ms 持续监控，不允许升高
"""

import sys
import time
import logging
import threading
from typing import Optional

from config.settings import get_config, update_config
from backend.video.frame_store import FrameStore
from backend.video.udp_receiver import UDPReceiver
from receiver.hailo_engine import HailoEngine, create_hailo_engine
from receiver.postprocess import YOLOv8Postprocessor
from receiver.target_selector import TargetSelector
from receiver.control_algorithm import ControlAlgorithm
from receiver.dry_run import DryRunOutput

logger = logging.getLogger("pipeline")


class Pipeline:
    """
    低延迟目标检测主循环。

    管理所有子模块的生命周期，协调数据流。
    """

    def __init__(self):
        self._cfg = get_config()
        self._running = False

        # 模块（延迟初始化）
        self._frame_store: Optional[FrameStore] = None
        self._receiver: Optional[UDPReceiver] = None
        self._engine = None        # HailoEngine or CPUBackend
        self._postprocessor: Optional[YOLOv8Postprocessor] = None
        self._target_selector: Optional[TargetSelector] = None
        self._control: Optional[ControlAlgorithm] = None
        self._dry_run: Optional[DryRunOutput] = None

        # 状态（线程安全）
        self._state_lock = threading.Lock()
        self._pipeline_state = {
            "running": False,
            "inference_fps": 0.0,
            "receive_fps": 0.0,
            "frame_age_ms": 0.0,
            "inference_ms": 0.0,
            "target_detected": False,
            "target_x": 0.0,
            "target_y": 0.0,
            "move_x": 0.0,
            "move_y": 0.0,
            "detections_count": 0,
            "enemy_count": 0,
            "ally_count": 0,
            "frames_skipped": 0,
            "receiver_connected": False,
        }

        # 延迟统计窗口
        self._inference_times: list = []     # 最近 N 次推理耗时 (ms)
        self._frame_ages: list = []          # 最近 N 次帧龄 (ms)
        self._fps_timestamps: list = []      # FPS 计算用

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def initialize(self) -> bool:
        """初始化所有模块"""
        logger.info("=" * 60)
        logger.info("Initializing Low-Latency Target Detection Pipeline")
        logger.info(f"Stream URL: {self._cfg.stream.stream_url}")
        logger.info(f"Resolution: {self._cfg.stream.frame_width}x{self._cfg.stream.frame_height}")
        logger.info(f"Target class: {self._cfg.target.target_class}")
        logger.info(f"Selection: {self._cfg.target.selection_strategy}")
        logger.info("=" * 60)

        # 1. 帧存储（容量=1）
        self._frame_store = FrameStore()
        logger.info("✓ FrameStore initialized (capacity=1, latest-frame-only)")

        # 2. 推理引擎
        try:
            if self._cfg.debug.use_cpu_backend:
                from debug.cpu_backend import CPUBackend
                self._engine = CPUBackend()
                if not self._engine.initialize():
                    logger.error("CPU backend initialization failed")
                    return False
                logger.info("✓ CPU Backend initialized (DEBUG MODE)")
            else:
                self._engine = create_hailo_engine()
                logger.info("✓ Hailo Engine initialized")
        except RuntimeError as e:
            msg = str(e)
            logger.error(f"Engine initialization failed: {msg}")
            # 给出可操作的诊断建议
            if "OUT_OF_PHYSICAL_DEVICES" in msg or "error: 74" in msg:
                logger.error(
                    "╔══════════════════════════════════════════════════════════╗\n"
                    "║  HAILO DEVICE NOT FOUND (error 74)                       ║\n"
                    "║                                                        ║\n"
                    "║  Possible causes:                                      ║\n"
                    "║  1. Hailo AI HAT+ not physically connected             ║\n"
                    "║  2. Another process is using the device                ║\n"
                    "║     → Check: sudo lsof /dev/hailo0                     ║\n"
                    "║  3. HailoRT driver not loaded                          ║\n"
                    "║     → Check: lsmod | grep hailo                        ║\n"
                    "║     → Load: sudo modprobe hailo_pci                    ║\n"
                    "║  4. Previous run left device in bad state              ║\n"
                    "║     → Full power-cycle the Raspberry Pi                ║\n"
                    "║                                                        ║\n"
                    "║  Workaround:                                           ║\n"
                    "║    python main.py --cpu-debug                          ║\n"
                    "║    (uses CPU backend, no Hailo required)               ║\n"
                    "╚══════════════════════════════════════════════════════════╝"
                )
            self._engine = None
            return False
        except Exception as e:
            logger.error(f"Engine initialization failed: {e}")
            self._engine = None
            return False

        # 3. 后处理（传递量化参数）
        self._postprocessor = YOLOv8Postprocessor()
        if hasattr(self._engine, 'output_quant_info'):
            self._postprocessor.set_quant_info(self._engine.output_quant_info)
            logger.info("✓ Quant info passed to postprocessor")
        logger.info("✓ Postprocessor initialized")

        # 4. 目标选择（默认 nearest_center）
        self._target_selector = TargetSelector()
        logger.info(
            f"✓ TargetSelector initialized "
            f"(strategy={self._target_selector.strategy}, "
            f"target_class={self._cfg.target.target_class})"
        )

        # 5. 控制算法
        self._control = ControlAlgorithm()
        logger.info(
            f"✓ ControlAlgorithm initialized "
            f"(deadzone_x={self._cfg.control.deadzone_x}, "
            f"deadzone_y={self._cfg.control.deadzone_y}, "
            f"ema_alpha={self._cfg.control.ema_alpha}, "
            f"pid=({self._cfg.control.pid_kp},{self._cfg.control.pid_ki},{self._cfg.control.pid_kd}))"
        )

        # 6. Dry Run
        self._dry_run = DryRunOutput()
        logger.info(f"✓ DryRunOutput initialized (dry_run={self._cfg.dry_run})")

        logger.info("=" * 60)
        logger.info("All modules initialized. Starting pipeline...")
        return True

    # ------------------------------------------------------------------
    # 启动
    # ------------------------------------------------------------------

    def start(self, local_test: bool = False):
        """启动管道。local_test=True 时使用本地生成测试帧，无需 UDP。"""
        engine_ok = self.initialize()

        if not engine_ok:
            logger.warning(
                "Engine initialization failed — pipeline will run in "
                "\"no-engine\" mode. Web UI is available for debugging."
            )
            self._running = True
            self._pipeline_state["running"] = True
            logger.info("Pipeline running in degraded mode (no engine). Press Ctrl+C to exit.")
            try:
                stop_event = threading.Event()
                import signal as _sig
                _sig.signal(_sig.SIGINT, lambda s, f: stop_event.set())
                _sig.signal(_sig.SIGTERM, lambda s, f: stop_event.set())
                while not stop_event.is_set():
                    stop_event.wait(1.0)
            except KeyboardInterrupt:
                pass
            finally:
                self.stop()
            return

        # 本地测试模式
        if local_test:
            logger.info("Running in LOCAL TEST mode (no UDP required)")
            self._running = True
            self._pipeline_state["running"] = True
            self._run_local_test_loop()
            return

        # ── 生产模式：启动 UDP 接收线程 ──
        if self._frame_store is None:
            logger.error("FrameStore is None")
            return

        self._receiver = UDPReceiver(self._frame_store)
        if not self._receiver.start():
            logger.error("Failed to start UDP MJPEG receiver")
            return

        self._pipeline_state["receiver_connected"] = True
        logger.info("✓ UDP MJPEG receiver thread started")

        # ── 等待首次数据到达（带超时）──
        logger.info("Waiting for OBS MJPEG stream (timeout: 15s)...")
        t_wait_start = time.monotonic()
        while self._receiver.is_connected and self._frame_store.seq == 0:
            time.sleep(0.1)
            elapsed = time.monotonic() - t_wait_start
            if elapsed > 15.0:
                logger.warning(
                    "⚠ No data received in 15s. Is OBS streaming?\n"
                    f"   Expected: OBS → udp://<this-ip>:{self._cfg.stream.stream_url.split(':')[-1].split('?')[0] if ':' in self._cfg.stream.stream_url else '5000'}\n"
                    "   Check OBS: Output → Recording → Custom FFmpeg Output\n"
                    "   URL: udp://192.168.50.2:5000?pkt_size=1316\n"
                    "   Container: mpjpeg, Video Encoder: mjpeg\n"
                    "   Continuing anyway — will recheck when data arrives."
                )
                break
        if self._frame_store.seq > 0:
            logger.info(f"✓ Receiving OBS MJPEG stream (seq={self._frame_store.seq})")

        # ── 启动推理主循环（主线程）──
        self._running = True
        self._pipeline_state["running"] = True
        logger.info("Pipeline inference loop starting...")

        self._run_main_loop()

    # ------------------------------------------------------------------
    # 主推理循环（主线程 —— 与接收线程分离）
    # ------------------------------------------------------------------

    def _run_main_loop(self):
        """
        UDP 接收(独立线程) → FrameStore → 推理(主线程) → 输出。

        关键：
          - 推理线程只取最新帧，旧帧直接丢弃
          - frame_age_ms 持续跟踪
          - 支持 inference_skip 跳帧
          - 接收断开不影响推理（无帧时返回 None → 控制衰减）
        """
        # 安装 SIGTERM 处理器，确保优雅退出
        import signal as _signal
        _sigterm_received = threading.Event()

        def _handle_sigterm(signum, frame):
            logger.info("Received SIGTERM — initiating graceful shutdown...")
            _sigterm_received.set()
            self._running = False

        _signal.signal(_signal.SIGTERM, _handle_sigterm)
        _signal.signal(_signal.SIGINT, lambda s, f: _sigterm_received.set())

        frame_idx = 0
        skip_counter = 0
        t_last_status = time.monotonic()
        t_last_inference = 0.0

        try:
            while self._running and not _sigterm_received.is_set():
                loop_start = time.perf_counter()

                # ── 推理跳帧控制 ──
                skip = self._cfg.hailo.inference_skip
                if skip > 1:
                    skip_counter += 1
                    if skip_counter % skip != 0:
                        # 跳过推理但仍更新状态（控制衰减）
                        with self._state_lock:
                            self._pipeline_state["frames_skipped"] += 1
                        # 小 sleep 避免空转
                        time.sleep(0.0005)
                        continue

                # 最大推理 FPS 限制
                max_fps = self._cfg.hailo.max_inference_fps
                if max_fps > 0:
                    min_interval = 1.0 / max_fps
                    now = time.monotonic()
                    if t_last_inference > 0 and (now - t_last_inference) < min_interval:
                        time.sleep(0.0005)
                        continue

                # ── 1. 获取最新帧及帧龄 ──
                frame, frame_age_ms = self._frame_store.get_with_age()

                if frame is None:
                    # 无帧：接收未就绪或断流
                    # 控制算法衰减到 0
                    if self._control:
                        fw = self._cfg.stream.frame_width
                        fh = self._cfg.stream.frame_height
                        self._control.compute(None, fw, fh)
                    time.sleep(0.002)
                    continue

                # ── 2. 处理帧 ──
                inference_ms, target, detections, move_x, move_y = self._process_frame(
                    frame, frame_idx
                )
                t_last_inference = time.monotonic()

                # ── 3. 更新状态 ──
                enemy_count = sum(
                    1 for d in detections
                    if d.class_id == self._cfg.target.enemy_class_id
                )
                ally_count = len(detections) - enemy_count

                self._update_state(
                    target=target,
                    move_x=move_x, move_y=move_y,
                    detections_count=len(detections),
                    enemy_count=enemy_count,
                    ally_count=ally_count,
                    frame_age_ms=frame_age_ms,
                    inference_ms=inference_ms,
                )

                # ── 4. 收集统计 ──
                self._inference_times.append(inference_ms)
                self._frame_ages.append(frame_age_ms)
                self._fps_timestamps.append(time.monotonic())
                # 限制窗口大小
                if len(self._inference_times) > 200:
                    self._inference_times = self._inference_times[-200:]
                if len(self._frame_ages) > 200:
                    self._frame_ages = self._frame_ages[-200:]
                if len(self._fps_timestamps) > 200:
                    self._fps_timestamps = self._fps_timestamps[-200:]

                # ── 5. 定期状态日志 ──
                now = time.monotonic()
                interval = self._cfg.debug.latency_log_interval
                if interval > 0 and now - t_last_status >= (interval / 60.0):
                    self._print_detailed_status(frame_age_ms, inference_ms, enemy_count, move_x, move_y)
                    t_last_status = now

                # ── 6. 如果 frame_age_ms 异常升高，打印警告 ──
                if frame_age_ms > 100.0 and frame_idx % 30 == 0:
                    logger.warning(
                        f"⚠ HIGH FRAME AGE: {frame_age_ms:.1f}ms — "
                        f"check for buffer buildup! (inference={inference_ms:.1f}ms)"
                    )

                frame_idx += 1

        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt")
        except Exception as e:
            logger.error(f"Pipeline main loop error: {e}", exc_info=True)
        finally:
            # 恢复默认信号处理
            _signal.signal(_signal.SIGTERM, _signal.SIG_DFL)
            _signal.signal(_signal.SIGINT, _signal.SIG_DFL)
            self.stop()

    # ------------------------------------------------------------------
    # 本地测试循环
    # ------------------------------------------------------------------

    def _run_local_test_loop(self):
        """本地测试模式：生成测试帧 → 推理 → 输出（无需 UDP）"""
        import numpy as np
        logger.info("Local test mode: generating test frames...")

        frame_idx = 0
        t_start = time.monotonic()

        try:
            while self._running:
                # 生成彩色测试帧 (1280x720)
                hue = (frame_idx * 7) % 180
                hsv = np.zeros((720, 1280, 3), dtype=np.uint8)
                hsv[:, :, 0] = hue
                hsv[:, :, 1] = 200
                hsv[:, :, 2] = 150 + (frame_idx % 106)

                try:
                    import cv2
                    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                except ImportError:
                    frame = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)

                t0 = time.perf_counter()
                inference_ms, target, detections, move_x, move_y = self._process_frame(frame, frame_idx)
                t1 = time.perf_counter()

                frame_idx += 1

                # 每 30 帧打印状态
                if frame_idx % 30 == 0:
                    elapsed = time.monotonic() - t_start
                    fps = frame_idx / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"[LOCAL TEST] Frame {frame_idx} | "
                        f"FPS: {fps:.1f} | "
                        f"Inference: {inference_ms:.1f}ms | "
                        f"Detections: {len(detections)} | "
                        f"Target: {target is not None}"
                    )

                time.sleep(0.001)

        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt")
        finally:
            self.stop()

    # ------------------------------------------------------------------
    # 单帧处理
    # ------------------------------------------------------------------

    def _process_frame(self, frame, frame_idx: int):
        """
        处理单帧：推理 → 后处理 → 目标选择 → 控制 → 输出。

        Returns:
            (inference_ms, target, detections, move_x, move_y)
        """
        h, w = frame.shape[:2]
        inference_ms = 0.0

        # ── 推理 ──
        t_inf_start = time.perf_counter()
        try:
            raw_outputs = self._engine.infer(frame)
        except Exception as e:
            logger.error(f"Inference error: {e}")
            raw_outputs = []
        t_inf_end = time.perf_counter()
        inference_ms = (t_inf_end - t_inf_start) * 1000.0

        # ── 后处理 ──
        detections = []
        if raw_outputs and self._postprocessor:
            detections = self._postprocessor.process(raw_outputs, w, h)

        # ── 目标选择（只锁 Enemy，选择最近中心）──
        target = None
        if detections and self._target_selector:
            target = self._target_selector.select(detections, w, h)

        # ── 控制算法（PID + EMA）──
        move_x, move_y = 0.0, 0.0
        if self._control:
            move_x, move_y = self._control.compute(target, w, h)

        # ── Dry Run 输出 ──
        if self._dry_run:
            target_info = None
            if target:
                target_info = (
                    f"{target.class_name} "
                    f"bbox=[{target.x1:.0f},{target.y1:.0f},"
                    f"{target.x2:.0f},{target.y2:.0f}] "
                    f"conf={target.confidence:.3f} "
                    f"center=({target.center[0]:.0f},{target.center[1]:.0f})"
                )
            self._dry_run.output(move_x, move_y, target is not None, target_info)

        return inference_ms, target, detections, move_x, move_y

    # ------------------------------------------------------------------
    # 状态更新
    # ------------------------------------------------------------------

    def _update_state(
        self, target, move_x, move_y,
        detections_count, enemy_count, ally_count,
        frame_age_ms, inference_ms,
    ):
        """线程安全地更新管道状态"""
        with self._state_lock:
            self._pipeline_state["target_detected"] = target is not None
            if target:
                self._pipeline_state["target_x"] = round(target.center[0], 1)
                self._pipeline_state["target_y"] = round(target.center[1], 1)
                self._pipeline_state["target_class"] = target.class_name
                self._pipeline_state["target_conf"] = round(target.confidence, 3)
            else:
                self._pipeline_state["target_x"] = 0.0
                self._pipeline_state["target_y"] = 0.0
                self._pipeline_state["target_class"] = ""
                self._pipeline_state["target_conf"] = 0.0
            self._pipeline_state["move_x"] = round(move_x, 4)
            self._pipeline_state["move_y"] = round(move_y, 4)
            self._pipeline_state["detections_count"] = detections_count
            self._pipeline_state["enemy_count"] = enemy_count
            self._pipeline_state["ally_count"] = ally_count
            self._pipeline_state["frame_age_ms"] = round(frame_age_ms, 2)
            self._pipeline_state["inference_ms"] = round(inference_ms, 2)

            # 计算平均
            if self._fps_timestamps and len(self._fps_timestamps) >= 2:
                dur = self._fps_timestamps[-1] - self._fps_timestamps[0]
                self._pipeline_state["inference_fps"] = (
                    round((len(self._fps_timestamps) - 1) / dur, 1) if dur > 0 else 0.0
                )
            if self._frame_ages:
                self._pipeline_state["avg_frame_age_ms"] = round(
                    sum(self._frame_ages) / len(self._frame_ages), 2
                )
            if self._inference_times:
                self._pipeline_state["avg_inference_ms"] = round(
                    sum(self._inference_times) / len(self._inference_times), 2
                )

            # 接收状态
            if self._receiver:
                self._pipeline_state["receiver_connected"] = self._receiver.is_connected
                self._pipeline_state["receive_fps"] = self._receiver.stats.get("receive_fps", 0.0)

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------

    def _print_detailed_status(self, frame_age_ms, inference_ms, enemy_count, move_x, move_y):
        """打印详细状态日志"""
        state = self._pipeline_state
        receiver_stats = self._receiver.stats if self._receiver else {}

        logger.info(
            f"📊 STATUS | "
            f"recv_fps={state.get('receive_fps', 0):.1f} | "
            f"inf_fps={state.get('inference_fps', 0):.1f} | "
            f"frame_age={frame_age_ms:.1f}ms | "
            f"inf_time={inference_ms:.1f}ms | "
            f"enemies={enemy_count} | "
            f"move=({move_x:+.1f},{move_y:+.1f}) | "
            f"conn={receiver_stats.get('connected', False)} | "
            f"dropped={receiver_stats.get('frames_dropped', 0)}"
        )

        # 如果设置了 verbose，打印更多细节
        if self._cfg.debug.verbose_frame_log and enemy_count > 0:
            logger.info(
                f"🎯 TARGET DETAIL | "
                f"class={state.get('target_class', '?')} | "
                f"center=({state.get('target_x', 0):.0f},{state.get('target_y', 0):.0f}) | "
                f"conf={state.get('target_conf', 0):.3f} | "
                f"dx={move_x:+.1f} dy={move_y:+.1f}"
            )

    # ------------------------------------------------------------------
    # 停止
    # ------------------------------------------------------------------

    def stop(self):
        """优雅停止所有模块"""
        self._running = False
        self._pipeline_state["running"] = False

        logger.info("Stopping pipeline...")

        if self._receiver:
            self._receiver.stop()
            logger.info("✓ Receiver stopped")

        if self._engine and hasattr(self._engine, 'shutdown'):
            self._engine.shutdown()
            logger.info("✓ Engine shutdown")

        # 通知 Web UI 线程停止
        try:
            from web_ui.app import shutdown_web_ui
            shutdown_web_ui()
            logger.info("✓ Web UI shutdown signaled")
        except Exception:
            pass

        logger.info("Pipeline stopped")

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def pipeline_state(self) -> dict:
        with self._state_lock:
            return dict(self._pipeline_state)

    @property
    def is_running(self) -> bool:
        return self._running

    def get_full_state(self) -> dict:
        """获取完整状态（用于 Web UI）"""
        state = self.pipeline_state
        engine_stats = getattr(self._engine, 'stats', {}) if self._engine else {}
        control_state = self._control.state if self._control else {}
        dry_run_stats = self._dry_run.stats if self._dry_run else {}
        frame_stats = self._frame_store.stats if self._frame_store else {}
        receiver_stats = self._receiver.stats if self._receiver else {}

        return {
            "pipeline": state,
            "engine": engine_stats,
            "control": control_state,
            "dry_run": dry_run_stats,
            "frame_store": frame_stats,
            "receiver": receiver_stats,
            "config": {
                "dry_run": self._cfg.dry_run,
                "use_cpu_backend": self._cfg.debug.use_cpu_backend,
                "target_strategy": self._cfg.target.selection_strategy,
                "target_class": self._cfg.target.target_class,
                "confidence_threshold": self._cfg.hailo.confidence_threshold,
                "stream_url": self._cfg.stream.stream_url,
                "deadzone_x": self._cfg.control.deadzone_x,
                "deadzone_y": self._cfg.control.deadzone_y,
                "aim_gain_x": self._cfg.control.aim_gain_x,
                "aim_gain_y": self._cfg.control.aim_gain_y,
                "ema_alpha": self._cfg.control.ema_alpha,
            },
        }


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=getattr(logging, get_config().debug.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("Low-Latency Target Detection Pipeline")
    logger.info(f"Role: {get_config().role}")
    logger.info(f"Backend: {'CPU (debug)' if get_config().debug.use_cpu_backend else 'Hailo AI HAT'}")
    logger.info(f"Dry Run: {get_config().dry_run}")

    pipeline = Pipeline()

    # 信号处理
    def signal_handler(sig, frame):
        logger.info(f"Received signal {sig}")
        pipeline.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    pipeline.start()


if __name__ == "__main__":
    main()
