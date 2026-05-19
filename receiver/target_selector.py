"""
目标选择器 —— 从检测结果中筛选 Enemy 并选出最佳目标。

策略:
  - "largest":        选择面积最大的 Enemy
  - "highest_conf":   选择置信度最高的 Enemy
  - "nearest_center": 选择距离画面中心最近的 Enemy（默认）

关键:
  - Ally 类别完全忽略，不参与瞄准
  - 只有 Enemy 类别参与目标选择
  - 多个 Enemy 时按策略选最优
"""

import logging
from typing import Optional, List

from config.settings import get_config, TargetSettings
from receiver.postprocess import Detection

logger = logging.getLogger(__name__)


class TargetSelector:
    """Enemy 目标筛选与选择（Ally 完全忽略）"""

    def __init__(self, settings: Optional[TargetSettings] = None):
        self._cfg = settings or get_config().target
        self._enemy_id = self._cfg.enemy_class_id
        self._enemy_name = self._cfg.enemy_class_name
        self._ally_id = self._cfg.ally_class_id
        self._strategy = self._cfg.selection_strategy
        self._edge_margin = self._cfg.edge_margin
        self._min_area_pct = self._cfg.min_area_pct
        self._max_area_pct = self._cfg.max_area_pct

    def select(
        self,
        detections: List[Detection],
        frame_width: int,
        frame_height: int,
    ) -> Optional[Detection]:
        """
        从检测列表中选出最佳 Enemy 目标。

        Ally 类别在此完全过滤掉，不参与任何选择逻辑。

        Args:
            detections: 所有检测结果
            frame_width, frame_height: 帧尺寸

        Returns:
            最佳 Enemy Detection 或 None
        """
        # 1. 分类统计
        enemies_raw = [d for d in detections if d.class_id == self._enemy_id]
        allies = [d for d in detections if d.class_id == self._ally_id]

        if not enemies_raw:
            if allies:
                logger.debug(
                    f"Ally detected ({len(allies)}) but NO Enemy — ignoring all"
                )
            return None

        # 2. 过滤边缘目标
        enemies = self._filter_edge(enemies_raw, frame_width, frame_height)
        if not enemies:
            logger.debug(f"All {len(enemies_raw)} Enemy(ies) at edge — filtered out")
            return None

        # 3. 过滤面积异常目标
        enemies = self._filter_area(enemies, frame_width * frame_height)
        if not enemies:
            logger.debug(f"All Enemy(ies) failed area filter")
            return None

        # 4. 按策略选择
        selected = self._select_by_strategy(enemies, frame_width, frame_height)

        if selected and len(enemies_raw) > 1:
            logger.debug(
                f"Selected {selected.class_name} "
                f"(conf={selected.confidence:.2f}, area={selected.area:.0f}px²) "
                f"from {len(enemies_raw)} Enemy(ies) [{len(allies)} Ally(ies) ignored]"
            )

        return selected

    def _filter_edge(
        self, detections: List[Detection], fw: int, fh: int
    ) -> List[Detection]:
        """过滤完全在画面边缘之外的目标"""
        result = []
        for d in detections:
            if (
                d.x2 > self._edge_margin
                and d.y2 > self._edge_margin
                and d.x1 < fw - self._edge_margin
                and d.y1 < fh - self._edge_margin
            ):
                result.append(d)
        return result

    def _filter_area(
        self, detections: List[Detection], frame_area: float
    ) -> List[Detection]:
        """过滤面积占比异常的目标"""
        result = []
        for d in detections:
            pct = (d.area / frame_area) * 100.0
            if self._min_area_pct <= pct <= self._max_area_pct:
                result.append(d)
        return result

    def _select_by_strategy(
        self, enemies: List[Detection], fw: int, fh: int
    ) -> Detection:
        """按配置策略选择最佳 Enemy 目标"""
        if len(enemies) == 1:
            return enemies[0]

        if self._strategy == "largest":
            return max(enemies, key=lambda d: d.area)

        elif self._strategy == "highest_conf":
            return max(enemies, key=lambda d: d.confidence)

        elif self._strategy == "nearest_center":
            cx, cy = fw / 2, fh / 2
            return min(
                enemies,
                key=lambda d: (d.center[0] - cx) ** 2 + (d.center[1] - cy) ** 2,
            )

        else:
            logger.warning(
                f"Unknown selection strategy '{self._strategy}', falling back to 'nearest_center'"
            )
            cx, cy = fw / 2, fh / 2
            return min(
                enemies,
                key=lambda d: (d.center[0] - cx) ** 2 + (d.center[1] - cy) ** 2,
            )

    @property
    def strategy(self) -> str:
        return self._strategy

    @strategy.setter
    def strategy(self, value: str):
        valid = {"largest", "highest_conf", "nearest_center"}
        if value not in valid:
            raise ValueError(f"Invalid strategy '{value}'. Valid: {valid}")
        self._strategy = value
