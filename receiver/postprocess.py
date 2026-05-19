"""
YOLOv8 Hailo HEF 后处理模块（HailoRT 5.1.1 UINT8 量化输出）。

将 Hailo 推理的 UINT8 量化输出反量化并转换为结构化检测结果。

本模块自动适配不同的 HEF 输出格式：
  格式 A（单输出）: (1, 84, 8400) → 标准 YOLOv8 raw logits
  格式 B（双输出拆分）: [(1, 8400, 2), (1, 8400, 64)] → 通道拆分
  格式 C（内置 NMS）: (1, N, 6) → 直接解析
"""

import logging
from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np

from config.settings import get_config, HailoSettings

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """单个检测结果"""
    x1: float          # 边界框左上 x (像素坐标, 原始帧尺寸)
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str = ""

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def __repr__(self):
        return (
            f"Detection({self.class_name}, conf={self.confidence:.3f}, "
            f"bbox=[{self.x1:.0f},{self.y1:.0f},{self.x2:.0f},{self.y2:.0f}])"
        )


class YOLOv8Postprocessor:
    """
    YOLOv8 HEF 输出后处理器。

    支持多种输出格式的自动检测与处理。
    """

    def __init__(self, settings: Optional[HailoSettings] = None):
        self._cfg = settings or get_config().hailo
        self._input_width = self._cfg.input_width
        self._input_height = self._cfg.input_height
        self._conf_thr = self._cfg.confidence_threshold
        self._iou_thr = self._cfg.nms_iou_threshold
        self._max_boxes = self._cfg.max_boxes
        self._class_names = get_config().target.class_names

        # 由外部设置的量化参数（HailoEngine 提供）
        self._quant_info: List[dict] = []

    def set_quant_info(self, quant_info: List[dict]):
        """设置输出量化参数（从 HailoEngine 获取）"""
        self._quant_info = quant_info

    def process(
        self,
        raw_outputs: List[np.ndarray],
        frame_width: int,
        frame_height: int,
    ) -> List[Detection]:
        """
        处理 Hailo 推理输出。

        Args:
            raw_outputs: HailoEngine.infer() 的返回值（UINT8 量化数组）
            frame_width, frame_height: 原始帧尺寸（用于坐标缩放）

        Returns:
            List[Detection]: 检测结果列表
        """
        if not raw_outputs:
            return []

        # 反量化所有输出
        dequantized = self._dequantize_outputs(raw_outputs)

        # 判断并解析格式
        detections = self._parse_outputs(dequantized, raw_outputs)

        if not detections:
            return []

        # 坐标缩放：从模型输入尺寸 → 原始帧尺寸
        scale_x = frame_width / self._input_width
        scale_y = frame_height / self._input_height
        for d in detections:
            d.x1 *= scale_x
            d.y1 *= scale_y
            d.x2 *= scale_x
            d.y2 *= scale_y

        return detections

    # ------------------------------------------------------------------
    # 反量化
    # ------------------------------------------------------------------

    def _dequantize_outputs(self, raw_outputs: List[np.ndarray]) -> List[np.ndarray]:
        """UINT8 → float32 反量化"""
        result = []
        for i, out in enumerate(raw_outputs):
            if out.dtype == np.uint8 and i < len(self._quant_info):
                qi = self._quant_info[i]
                # dequant: float_val = (uint8_val - zp) * scale
                fp = (out.astype(np.float32) - qi["zp"]) * qi["scale"]
                result.append(fp)
            else:
                result.append(out.astype(np.float32))
        return result

    # ------------------------------------------------------------------
    # 输出格式解析
    # ------------------------------------------------------------------

    def _parse_outputs(
        self, dequantized: List[np.ndarray], raw: List[np.ndarray]
    ) -> List[Detection]:
        """
        自适应解析多种输出格式。
        """
        if len(dequantized) == 1:
            return self._parse_single_output(dequantized[0])
        elif len(dequantized) == 2:
            return self._parse_split_output(dequantized[0], dequantized[1])
        else:
            logger.warning(f"Unexpected output count: {len(dequantized)}")
            return self._parse_single_output(dequantized[0])

    def _parse_single_output(self, output: np.ndarray) -> List[Detection]:
        """
        解析单输出格式（标准 YOLOv8: (1, 84, 8400) 或 NMS 格式）。
        """
        if output.ndim != 3:
            logger.warning(f"Unexpected output ndim: {output.ndim}")
            return []

        _, dim1, dim2 = output.shape

        # 判断 NMS 格式 vs raw 格式
        if dim1 in (84, 85) and dim1 > dim2:
            # Raw YOLOv8 输出: (1, 84, 8400)
            return self._decode_yolov8_raw(output)
        elif dim1 >= 5 and dim1 < dim2:
            # NMS 输出: (1, N, 5+classes)
            return self._decode_nms_output(output)
        else:
            # 尝试 raw 解码
            return self._decode_yolov8_raw(output)

    def _parse_split_output(
        self, out0: np.ndarray, out1: np.ndarray
    ) -> List[Detection]:
        """
        解析双输出拆分格式。

        典型情况：
          - out0: (1, 8400, 2) — bbox 部分参数
          - out1: (1, 8400, 64) — 剩余 bbox 参数 + 类别得分

        尝试组装为完整的 (1, N, C) 格式后解码。
        """
        # 尝试将两个输出合并
        # out0: (1, 8400, A), out1: (1, 8400, B) → concat → (1, 8400, A+B)
        if out0.ndim == 3 and out1.ndim == 3:
            combined = np.concatenate([out0, out1], axis=-1)  # (1, 8400, A+B)
            logger.debug(f"Combined split output shape: {combined.shape}")
            # 作为 raw 格式解码
            return self._decode_split_combined(combined)

        logger.warning(f"Cannot parse split outputs: shapes {out0.shape}, {out1.shape}")
        return []

    def _decode_split_combined(self, combined: np.ndarray) -> List[Detection]:
        """
        解码合并后的拆分输出。

        combined: (1, 8400, C) where C 可能是:
          - 66 = 4(bbox) + 62(classes)  → YOLOv8 62-class
          - 5 = 4(bbox) + 1(class)      → single-class
          - 85 = 4(bbox) + 1(conf) + 80(classes)

        我们假设前 4 通道是 bbox (cx,cy,w,h)，剩余是 class scores。
        """
        output = combined[0]  # (8400, C)
        C = output.shape[-1]

        # 尝试确定 num_classes
        # 常见的 YOLOv8 配置：C = 4 + num_classes 或 C = 5 + num_classes
        if C >= 5:
            bbox_dim = 4
            num_classes = C - bbox_dim
        else:
            logger.warning(f"Combined channels ({C}) too few for YOLOv8")
            return []

        bbox_raw = output[:, :bbox_dim]       # (8400, 4)
        scores_raw = output[:, bbox_dim:]      # (8400, num_classes)

        # 应用 sigmoid（如果模型输出未包含）
        # YOLOv8 Hailo 输出通常已包含 sigmoid，但为了安全，
        # 如果值域看起来不像概率（>1 或 <-1），再应用 sigmoid
        if np.any(scores_raw > 1.0) or np.any(scores_raw < 0.0):
            scores_raw = 1.0 / (1.0 + np.exp(-scores_raw))

        max_scores = np.max(scores_raw, axis=-1)
        class_ids = np.argmax(scores_raw, axis=-1)

        mask = max_scores >= self._conf_thr
        if not np.any(mask):
            return []

        boxes = bbox_raw[mask]
        scores = max_scores[mask]
        class_ids = class_ids[mask]

        # cx,cy,w,h → x1,y1,x2,y2
        boxes_xyxy = self._cxcywh_to_xyxy(boxes)

        # NMS
        keep = self._nms(boxes_xyxy, scores)
        boxes_xyxy = boxes_xyxy[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        # 限制最大框数
        if len(boxes_xyxy) > self._max_boxes:
            order = np.argsort(scores)[::-1][:self._max_boxes]
            boxes_xyxy = boxes_xyxy[order]
            scores = scores[order]
            class_ids = class_ids[order]

        return [
            Detection(
                x1=float(b[0]), y1=float(b[1]),
                x2=float(b[2]), y2=float(b[3]),
                confidence=float(s),
                class_id=int(c),
                class_name=self._class_names[int(c)] if int(c) < len(self._class_names) else f"class_{c}",
            )
            for b, s, c in zip(boxes_xyxy, scores, class_ids)
        ]

    # ------------------------------------------------------------------
    # 标准 YOLOv8 raw 解码
    # ------------------------------------------------------------------

    def _decode_yolov8_raw(self, output: np.ndarray) -> List[Detection]:
        """
        解码标准 YOLOv8 raw 输出: (1, 84, 8400)。
        """
        output = output[0]                   # (84, 8400)
        output = np.transpose(output, (1, 0))  # (8400, 84)

        bbox_raw = output[:, :4]
        scores_raw = output[:, 4:]

        # sigmoid if needed
        if np.any(scores_raw > 1.0) or np.any(scores_raw < 0.0):
            scores_raw = 1.0 / (1.0 + np.exp(-scores_raw))

        max_scores = np.max(scores_raw, axis=1)
        class_ids = np.argmax(scores_raw, axis=1)

        mask = max_scores >= self._conf_thr
        if not np.any(mask):
            return []

        boxes = bbox_raw[mask]
        scores = max_scores[mask]
        class_ids = class_ids[mask]

        boxes_xyxy = self._cxcywh_to_xyxy(boxes)
        keep = self._nms(boxes_xyxy, scores)

        boxes_xyxy = boxes_xyxy[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        if len(boxes_xyxy) > self._max_boxes:
            order = np.argsort(scores)[::-1][:self._max_boxes]
            boxes_xyxy = boxes_xyxy[order]
            scores = scores[order]
            class_ids = class_ids[order]

        return [
            Detection(
                x1=float(b[0]), y1=float(b[1]),
                x2=float(b[2]), y2=float(b[3]),
                confidence=float(s),
                class_id=int(c),
                class_name=self._class_names[int(c)] if int(c) < len(self._class_names) else f"class_{c}",
            )
            for b, s, c in zip(boxes_xyxy, scores, class_ids)
        ]

    def _decode_nms_output(self, output: np.ndarray) -> List[Detection]:
        """解析内置 NMS 格式"""
        output = output[0]
        detections = []
        for row in output:
            x1, y1, x2, y2, conf = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
            if conf < self._conf_thr:
                continue
            if len(row) > 5:
                class_scores = row[5:]
                class_id = int(np.argmax(class_scores))
            else:
                class_id = 0
            detections.append(Detection(
                x1=x1, y1=y1, x2=x2, y2=y2,
                confidence=conf,
                class_id=class_id,
                class_name=self._class_names[class_id] if class_id < len(self._class_names) else f"class_{class_id}",
            ))
        return detections[:self._max_boxes]

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------

    @staticmethod
    def _cxcywh_to_xyxy(bboxes: np.ndarray) -> np.ndarray:
        """cx,cy,w,h → x1,y1,x2,y2"""
        result = np.zeros_like(bboxes)
        result[:, 0] = bboxes[:, 0] - bboxes[:, 2] / 2
        result[:, 1] = bboxes[:, 1] - bboxes[:, 3] / 2
        result[:, 2] = bboxes[:, 0] + bboxes[:, 2] / 2
        result[:, 3] = bboxes[:, 1] + bboxes[:, 3] / 2
        return result

    def _nms(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """经典 NMS（NumPy 实现）"""
        if len(boxes) == 0:
            return np.array([], dtype=int)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-10)

            inds = np.where(iou <= self._iou_thr)[0]
            order = order[inds + 1]

        return np.array(keep, dtype=int)
