"""
Hailo AI HAT+ 推理引擎封装 —— HailoRT 5.1.1 API。

使用 InferModel / ConfiguredInferModel / Bindings 模式。
模型使用 UINT8 量化输入/输出，无需手动 normalize。

依赖：hailo_platform（随 HailoRT 安装）
安装：sudo apt install hailort
"""

import time
import threading
import logging
from typing import Optional, List, Tuple
from collections import deque

import numpy as np

from config.settings import get_config, HailoSettings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HailoRT 导入 —— 在非 Hailo 环境下优雅降级
# ---------------------------------------------------------------------------
_HAILO_AVAILABLE = False
_hailo_import_error: Optional[str] = None

try:
    from hailo_platform import VDevice, FormatType  # noqa: F401
    _HAILO_AVAILABLE = True
except ImportError as e:
    _hailo_import_error = (
        f"hailo_platform not installed. "
        f"Install HailoRT: sudo apt install hailort. "
        f"Original error: {e}"
    )


# ---------------------------------------------------------------------------
# 推理统计
# ---------------------------------------------------------------------------

class InferenceStats:
    """推理性能统计（滑动窗口）"""

    def __init__(self, window_size: int = 100):
        self._preprocess_times: deque[float] = deque(maxlen=window_size)
        self._inference_times: deque[float] = deque(maxlen=window_size)
        self._total_frames: int = 0
        self._drop_frames: int = 0
        self._lock = threading.Lock()

    def record(self, pre_ms: float, inf_ms: float, dropped: bool = False):
        with self._lock:
            self._preprocess_times.append(pre_ms)
            self._inference_times.append(inf_ms)
            self._total_frames += 1
            if dropped:
                self._drop_frames += 1

    @property
    def summary(self) -> dict:
        with self._lock:
            def avg(dq):
                return sum(dq) / len(dq) if dq else 0.0

            def p95(dq):
                if not dq:
                    return 0.0
                return sorted(dq)[int(len(dq) * 0.95)]

            total_avg = avg(self._preprocess_times) + avg(self._inference_times)
            return {
                "total_frames": self._total_frames,
                "dropped_frames": self._drop_frames,
                "avg_preprocess_ms": round(avg(self._preprocess_times), 2),
                "avg_inference_ms": round(avg(self._inference_times), 2),
                "avg_total_ms": round(total_avg, 2),
                "p95_inference_ms": round(p95(self._inference_times), 2),
                "effective_fps": round(1000.0 / total_avg, 1) if total_avg > 0 else 0,
            }


# ---------------------------------------------------------------------------
# 主引擎类
# ---------------------------------------------------------------------------

class HailoEngine:
    """
    Hailo AI HAT+ YOLOv8 推理引擎（HailoRT 5.1.1）。

    模型信息（自动检测）:
      - 输入: UINT8 NHWC (640, 640, 3)
      - 输出: 2 个 UINT8 量化张量
      - 延迟: ~12ms, ~80 FPS

    用法:
        engine = HailoEngine("models/best_h10h.hef")
        engine.initialize()
        outputs = engine.infer(frame)  # frame: uint8 BGR (H, W, 3)
    """

    def __init__(self, hef_path: Optional[str] = None, settings: Optional[HailoSettings] = None):
        self._cfg = settings or get_config().hailo
        self._hef_path = hef_path or self._cfg.hef_path
        self._device = None
        self._infer_model = None
        self._configured_model = None
        self._input_name: str = ""
        self._output_names: List[str] = []
        self._input_shape: Tuple[int, ...] = ()
        self._output_shapes: List[Tuple[int, ...]] = []
        self._output_quant: List[dict] = []
        self._initialized = False
        self._stats = InferenceStats(window_size=self._cfg.perf_window_size)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def initialize(self) -> bool:
        """
        初始化 Hailo 设备并加载 HEF 模型。
        Returns: True 如果成功。
        """
        if not _HAILO_AVAILABLE:
            logger.error(
                f"HailoRT not available. {_hailo_import_error}\n"
                f"Install: sudo apt install hailort\n"
                f"Or enable CPU debug backend in config."
            )
            return False

        if self._initialized:
            logger.warning("HailoEngine already initialized")
            return True

        logger.info(f"Initializing Hailo device, loading HEF: {self._hef_path}")

        try:
            from hailo_platform import VDevice, FormatType

            # 1. 打开设备
            self._device = VDevice()
            ids = self._device.get_physical_devices_ids()
            logger.info(f"Device opened, IDs: {ids}")

            # 2. 创建 InferModel（HailoRT 5.x API）
            self._infer_model = self._device.create_infer_model(self._hef_path, "")

            # 3. 获取输入信息
            self._input_name = self._infer_model.input_names[0]
            inp = self._infer_model.input(self._input_name)
            self._input_shape = tuple(inp.shape)
            logger.info(
                f"Input: '{self._input_name}' shape={self._input_shape} "
                f"format={inp.format.type}"
            )

            # 4. 获取输出信息
            self._output_names = list(self._infer_model.output_names)
            self._output_shapes = []
            self._output_quant = []
            for name in self._output_names:
                out = self._infer_model.output(name)
                shape = tuple(out.shape)
                self._output_shapes.append(shape)
                qi_list = out.quant_infos
                if qi_list:
                    qi = qi_list[0]
                    self._output_quant.append({
                        "zp": float(qi.qp_zp),
                        "scale": float(qi.qp_scale),
                    })
                else:
                    self._output_quant.append({"zp": 0.0, "scale": 1.0})
                logger.info(
                    f"Output: '{name}' shape={shape} format={out.format.type} "
                    f"zp={self._output_quant[-1]['zp']:.4f} "
                    f"scale={self._output_quant[-1]['scale']:.6f}"
                )

            # 5. 设置 batch_size 并配置
            self._infer_model.set_batch_size(self._cfg.batch_size)
            self._configured_model = self._infer_model.configure()
            logger.info("Model configured successfully")

            # 6. 预分配输出 buffers（用于每帧复用）
            self._output_buffers = {}
            for name, shape in zip(self._output_names, self._output_shapes):
                self._output_buffers[name] = np.zeros(shape, dtype=np.uint8)

            self._initialized = True
            logger.info("HailoEngine initialized successfully")
            return True

        except Exception as e:
            logger.error(f"HailoEngine initialization failed: {e}", exc_info=True)
            self._cleanup()
            return False

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------

    def infer(self, frame: np.ndarray) -> List[np.ndarray]:
        """
        对单帧执行推理。

        Args:
            frame: BGR 格式 numpy 数组 (H, W, 3)，uint8。
                   引擎会自动 resize 到模型输入尺寸。

        Returns:
            List[np.ndarray]: 原始 UINT8 量化输出张量列表。
            后处理由 postprocess 模块负责（含反量化）。

        Raises:
            RuntimeError: 如果引擎未初始化或推理失败。
        """
        if not self._initialized:
            raise RuntimeError("HailoEngine not initialized. Call initialize() first.")

        t0 = time.perf_counter()

        # 预处理：resize + 格式对齐（保持 uint8）
        input_tensor = self._preprocess(frame)
        t1 = time.perf_counter()

        # Hailo 推理
        with self._lock:
            try:
                outputs = self._run_inference(input_tensor)
            except Exception as e:
                logger.error(f"Inference error: {e}")
                self._stats.record(
                    pre_ms=(t1 - t0) * 1000,
                    inf_ms=0,
                    dropped=True,
                )
                raise RuntimeError(f"Hailo inference failed: {e}") from e

        t2 = time.perf_counter()
        self._stats.record(
            pre_ms=(t1 - t0) * 1000,
            inf_ms=(t2 - t1) * 1000,
        )

        return outputs

    def _run_inference(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        """执行单次推理，返回输出 numpy 数组列表"""
        if self._configured_model is None:
            raise RuntimeError("Model not configured")

        # 创建 bindings
        bindings = self._configured_model.create_bindings(
            input_buffers={self._input_name: input_tensor},
            output_buffers=dict(self._output_buffers),
        )

        # 运行推理
        self._configured_model.run([bindings], timeout=10000)

        # 提取输出（复制以避免被下一帧覆盖）
        results = []
        for name in self._output_names:
            buf = bindings.output(name).get_buffer()
            results.append(np.array(buf, copy=True))

        return results

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        预处理 BGR frame → Hailo 输入张量。

        此模型需要 UINT8 NHWC (H, W, 3)，与 OpenCV BGR 格式一致。
        仅需 resize，无需 BGR→RGB 转换，无需 normalize。
        """
        import cv2

        h, w = self._input_shape[0], self._input_shape[1]
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

        # 确保 contiguous
        if not frame.flags['C_CONTIGUOUS']:
            frame = np.ascontiguousarray(frame)

        return frame

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def stats(self) -> dict:
        return self._stats.summary

    @property
    def is_ready(self) -> bool:
        return self._initialized

    @property
    def input_shape(self) -> Tuple[int, int]:
        if len(self._input_shape) >= 2:
            return (self._input_shape[0], self._input_shape[1])
        return (self._cfg.input_height, self._cfg.input_width)

    @property
    def output_shapes(self) -> List[Tuple[int, ...]]:
        return list(self._output_shapes)

    @property
    def output_quant_info(self) -> List[dict]:
        return list(self._output_quant)

    @property
    def output_names(self) -> List[str]:
        return list(self._output_names)

    # ------------------------------------------------------------------
    # 清理
    # ------------------------------------------------------------------

    def shutdown(self):
        """释放 Hailo 设备资源"""
        self._cleanup()
        self._initialized = False
        logger.info("HailoEngine shut down")

    def _cleanup(self):
        """内部清理"""
        self._configured_model = None
        self._infer_model = None
        if self._device is not None:
            try:
                self._device.release()
            except Exception:
                pass
            self._device = None
        self._output_buffers = {}

    def __del__(self):
        self._cleanup()


# ---------------------------------------------------------------------------
# 便捷工厂函数
# ---------------------------------------------------------------------------

def create_hailo_engine(hef_path: Optional[str] = None) -> HailoEngine:
    """创建并初始化 Hailo 引擎（便捷函数）"""
    engine = HailoEngine(hef_path=hef_path)
    success = engine.initialize()
    if not success:
        raise RuntimeError(
            "Failed to initialize Hailo engine. "
            "Ensure Hailo AI HAT+ is connected and HailoRT is installed."
        )
    return engine
