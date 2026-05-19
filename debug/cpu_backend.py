"""
CPU 调试备用后端 —— 使用 ultralytics YOLO 进行推理。

⚠ 仅在 debug.use_cpu_backend=True 时使用！
⚠ 默认后端始终是 Hailo AI HAT。
⚠ 不要在 Raspberry Pi 上使用此模块 —— 仅用于 PC 端调试。
"""

import logging
import time
from typing import Optional, List
from collections import deque

import numpy as np

from config.settings import get_config, DebugSettings
from receiver.postprocess import YOLOv8Postprocessor

logger = logging.getLogger(__name__)

_ULTRALYTICS_AVAILABLE = False
_ultra_import_error: Optional[str] = None

try:
    from ultralytics import YOLO  # noqa: F401
    _ULTRALYTICS_AVAILABLE = True
except ImportError as e:
    _ultra_import_error = (
        f"ultralytics not installed. "
        f"Install: pip install ultralytics. "
        f"Original error: {e}"
    )


class CPUBackend:
    """
    CPU YOLO 备用推理后端。

    仅用于 PC 端调试，性能远低于 Hailo AI HAT。
    """

    def __init__(self, model_path: Optional[str] = None, settings: Optional[DebugSettings] = None):
        self._cfg = settings or get_config().debug
        self._model_path = model_path or self._cfg.cpu_model_path
        self._model = None
        self._postprocessor = YOLOv8Postprocessor()
        self._times: deque[float] = deque(maxlen=100)

    def initialize(self) -> bool:
        """加载 YOLO 模型"""
        if not _ULTRALYTICS_AVAILABLE:
            logger.error(f"ultralytics not available: {_ultra_import_error}")
            return False

        if not self._model_path:
            logger.error(
                "CPU model path is empty. Set debug.cpu_model_path in config "
                "or provide a .pt file path."
            )
            return False

        logger.info(f"Loading CPU model: {self._model_path}")
        try:
            from ultralytics import YOLO
            self._model = YOLO(self._model_path)
            logger.info("CPU model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load CPU model: {e}")
            return False

    def infer(self, frame: np.ndarray) -> List[np.ndarray]:
        """
        使用 ultralytics YOLO 推理，返回 Hailo 兼容格式。

        Args:
            frame: BGR numpy (H, W, 3)

        Returns:
            List[np.ndarray]: 模拟 Hailo 输出格式 (1, 84, 8400)
        """
        if self._model is None:
            raise RuntimeError("CPU backend not initialized. Call initialize() first.")

        t0 = time.perf_counter()
        results = self._model(frame, verbose=False)
        t1 = time.perf_counter()
        self._times.append((t1 - t0) * 1000)

        if not results or len(results) == 0:
            return [np.zeros((1, 84, 8400), dtype=np.float32)]

        # 尝试提取 raw 输出（如果模型支持）
        result = results[0]
        if hasattr(result, 'boxes') and result.boxes is not None:
            # 将 ultralytics 结果转换为 Hailo raw 格式
            return self._ultra_to_raw(result)
        return [np.zeros((1, 84, 8400), dtype=np.float32)]

    def _ultra_to_raw(self, result) -> List[np.ndarray]:
        """
        将 ultralytics 检测结果转换为 Hailo raw 输出格式。

        这允许后处理模块以统一方式处理两种后端的输出。
        """
        # 创建模拟 raw 张量 (1, 84, 8400)
        fake_raw = np.zeros((1, 84, 8400), dtype=np.float32)
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            # 将检测结果填入模拟张量
            for i, box in enumerate(boxes):
                if i >= 8400:
                    break
                xyxy = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = box.cls[0].cpu().numpy()
                # 格式: cx, cy, w, h (归一化)
                cx = (xyxy[0] + xyxy[2]) / 2 / result.orig_shape[1]
                cy = (xyxy[1] + xyxy[3]) / 2 / result.orig_shape[0]
                w = (xyxy[2] - xyxy[0]) / result.orig_shape[1]
                h = (xyxy[3] - xyxy[1]) / result.orig_shape[0]
                fake_raw[0, 0, i] = cx
                fake_raw[0, 1, i] = cy
                fake_raw[0, 2, i] = w
                fake_raw[0, 3, i] = h
                fake_raw[0, 4 + int(cls), i] = conf
        return [fake_raw]

    @property
    def stats(self) -> dict:
        avg = sum(self._times) / len(self._times) if self._times else 0
        return {
            "avg_inference_ms": round(avg, 2),
            "effective_fps": round(1000.0 / avg, 1) if avg > 0 else 0,
            "backend": "CPU (ultralytics)",
        }

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def shutdown(self):
        """释放资源"""
        self._model = None
        logger.info("CPU backend shutdown")


# ---------------------------------------------------------------------------
# 统一推理接口
# ---------------------------------------------------------------------------

def create_backend():
    """
    根据配置创建推理后端。

    Returns:
        HailoEngine 或 CPUBackend
    """
    cfg = get_config()
    if cfg.debug.use_cpu_backend:
        logger.warning("⚠ Using CPU backend (debug mode). Switch to Hailo for production.")
        backend = CPUBackend()
        if not backend.initialize():
            raise RuntimeError("CPU backend initialization failed")
        return backend
    else:
        from receiver.hailo_engine import create_hailo_engine
        return create_hailo_engine()
