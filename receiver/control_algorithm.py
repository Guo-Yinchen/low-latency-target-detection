"""
控制算法 —— 将目标位置转换为 move_x / move_y 位移量。

核心逻辑:
  1. 计算目标 bbox 中心到画面中心的像素偏移 (dx, dy)
  2. 应用独立 XY 死区 (deadzone_x, deadzone_y)
  3. 应用增益系数 (aim_gain_x, aim_gain_y)
  4. 限制单帧最大移动量 (max_move_x, max_move_y)
  5. PID 控制器（可选，叠加输出）
  6. EMA 平滑（低通滤波，消除高频抖动）
  7. 目标丢失时衰减到 0（lost_target_decay）
  8. 可选: 反作用力阻力 (resistance_gain)
  9. 可选: 预测超前量 (prediction_frames)

关键:
  - 没有目标时 mouse 输出立即按 lost_target_decay 衰减
  - 不会出现"画圆""左右乱晃"问题
  - 所有参数可配置，不写死
"""

import logging
from typing import Optional, Tuple
from collections import deque

from config.settings import get_config, ControlSettings
from receiver.postprocess import Detection

logger = logging.getLogger(__name__)


class ControlAlgorithm:
    """
    目标追踪控制算法（PID + EMA + 死区）。

    输入: 选中的 Enemy Detection + 画面尺寸
    输出: (move_x, move_y) 归一化到像素单位

    dry_run 模式下仅打印，不执行任何 HID 操作。
    """

    def __init__(self, settings: Optional[ControlSettings] = None):
        self._cfg = settings or get_config().control

        # 增益
        self._gain_x = self._cfg.aim_gain_x
        self._gain_y = self._cfg.aim_gain_y

        # 死区（独立 XY）
        self._deadzone_x = self._cfg.deadzone_x
        self._deadzone_y = self._cfg.deadzone_y

        # 最大移动量（独立 XY）
        self._max_move_x = self._cfg.max_move_x
        self._max_move_y = self._cfg.max_move_y

        # EMA 平滑
        self._ema_alpha = self._cfg.ema_alpha

        # PID 参数
        self._pid_kp = self._cfg.pid_kp
        self._pid_ki = self._cfg.pid_ki
        self._pid_kd = self._cfg.pid_kd

        # 目标丢失衰减
        self._lost_decay = self._cfg.lost_target_decay

        # 其他
        self._resistance = self._cfg.resistance_gain
        self._pred_frames = self._cfg.prediction_frames

        # ── 状态变量 ──
        # EMA 输出
        self._ema_x: float = 0.0
        self._ema_y: float = 0.0
        self._ema_initialized: bool = False

        # PID 积分项
        self._pid_integral_x: float = 0.0
        self._pid_integral_y: float = 0.0
        self._pid_prev_error_x: float = 0.0
        self._pid_prev_error_y: float = 0.0
        self._pid_initialized: bool = False

        # 预测用历史位置
        self._history: deque[Tuple[float, float]] = deque(
            maxlen=max(self._pred_frames + 1, 5)
        )

    # ------------------------------------------------------------------
    # 主计算
    # ------------------------------------------------------------------

    def compute(
        self,
        target: Optional[Detection],
        frame_width: int,
        frame_height: int,
    ) -> Tuple[float, float]:
        """
        计算 move_x, move_y。

        Args:
            target: 选中的 Enemy 目标（None = 没有目标）
            frame_width, frame_height: 画面尺寸

        Returns:
            (move_x, move_y): 像素单位移动量
        """
        if target is None:
            return self._handle_no_target()

        # 1. 目标中心（+ aim_offset）
        tx, ty = target.center
        tx += self._cfg.aim_offset_x
        ty += self._cfg.head_offset_y

        # 2. 画面中心
        cx, cy = frame_width / 2, frame_height / 2

        # 3. 像素误差
        error_x = tx - cx
        error_y = ty - cy

        # 4. 预测超前（如果启用）
        if self._pred_frames > 0 and len(self._history) >= 2:
            error_x, error_y = self._apply_prediction(error_x, error_y, tx, ty)

        # 5. 记录历史
        self._history.append((tx, ty))

        # 6. 独立 XY 死区
        raw_x = self._apply_deadzone_axis(error_x, self._deadzone_x)
        raw_y = self._apply_deadzone_axis(error_y, self._deadzone_y)

        # 7. 增益
        raw_x *= self._gain_x
        raw_y *= self._gain_y

        # 8. 反作用力阻力
        if self._resistance > 0:
            dist = (raw_x**2 + raw_y**2) ** 0.5
            if dist > 0:
                resistance = 1.0 / (1.0 + self._resistance * dist)
                raw_x *= resistance
                raw_y *= resistance

        # 9. 限制单帧最大移动量
        raw_x = max(-self._max_move_x, min(self._max_move_x, raw_x))
        raw_y = max(-self._max_move_y, min(self._max_move_y, raw_y))

        # 10. PID 控制（叠加在 raw 输出之上）
        pid_x, pid_y = self._apply_pid(error_x, error_y)
        move_x = raw_x + pid_x
        move_y = raw_y + pid_y

        # 再次限制（PID 叠加后不能超过最大值）
        move_x = max(-self._max_move_x, min(self._max_move_x, move_x))
        move_y = max(-self._max_move_y, min(self._max_move_y, move_y))

        # 11. EMA 平滑
        if not self._ema_initialized:
            self._ema_x = move_x
            self._ema_y = move_y
            self._ema_initialized = True
        else:
            self._ema_x = self._ema_x * (1.0 - self._ema_alpha) + move_x * self._ema_alpha
            self._ema_y = self._ema_y * (1.0 - self._ema_alpha) + move_y * self._ema_alpha

        return self._ema_x, self._ema_y

    # ------------------------------------------------------------------
    # 无目标处理
    # ------------------------------------------------------------------

    def _handle_no_target(self) -> Tuple[float, float]:
        """
        没有检测到目标时：
          - EMA 输出按 lost_target_decay 衰减
          - PID 积分归零
          - 清除历史
        """
        # EMA 衰减
        self._ema_x *= self._lost_decay
        self._ema_y *= self._lost_decay
        self._ema_initialized = False

        # PID 重置
        self._pid_integral_x = 0.0
        self._pid_integral_y = 0.0
        self._pid_prev_error_x = 0.0
        self._pid_prev_error_y = 0.0
        self._pid_initialized = False

        # 清除预测历史
        self._history.clear()

        # 衰减到接近 0 就彻底归零
        if abs(self._ema_x) < 0.01:
            self._ema_x = 0.0
        if abs(self._ema_y) < 0.01:
            self._ema_y = 0.0

        return self._ema_x, self._ema_y

    # ------------------------------------------------------------------
    # 死区
    # ------------------------------------------------------------------

    def _apply_deadzone_axis(self, value: float, deadzone: float) -> float:
        """
        对单轴应用死区。
        死区外保持连续性（不跳变）。
        """
        if abs(value) < deadzone:
            return 0.0
        sign = 1.0 if value > 0 else -1.0
        return sign * (abs(value) - deadzone)

    # ------------------------------------------------------------------
    # PID 控制器
    # ------------------------------------------------------------------

    def _apply_pid(self, error_x: float, error_y: float) -> Tuple[float, float]:
        """
        PID 控制器 —— 叠加到原始输出上。

        P: 比例项 — 直接响应误差
        I: 积分项 — 消除稳态误差（有限幅）
        D: 微分项 — 抑制超调
        """
        if self._pid_kp == 0 and self._pid_ki == 0 and self._pid_kd == 0:
            return 0.0, 0.0

        if not self._pid_initialized:
            self._pid_prev_error_x = error_x
            self._pid_prev_error_y = error_y
            self._pid_integral_x = 0.0
            self._pid_integral_y = 0.0
            self._pid_initialized = True
            return 0.0, 0.0

        # X 轴
        p_x = self._pid_kp * error_x
        self._pid_integral_x += error_x
        # 积分限幅（防止积分饱和）
        integral_limit = self._max_move_x * 0.5
        self._pid_integral_x = max(-integral_limit, min(integral_limit, self._pid_integral_x))
        i_x = self._pid_ki * self._pid_integral_x
        d_x = self._pid_kd * (error_x - self._pid_prev_error_x)
        pid_x = p_x + i_x + d_x
        self._pid_prev_error_x = error_x

        # Y 轴
        p_y = self._pid_kp * error_y
        self._pid_integral_y += error_y
        integral_limit = self._max_move_y * 0.5
        self._pid_integral_y = max(-integral_limit, min(integral_limit, self._pid_integral_y))
        i_y = self._pid_ki * self._pid_integral_y
        d_y = self._pid_kd * (error_y - self._pid_prev_error_y)
        pid_y = p_y + i_y + d_y
        self._pid_prev_error_y = error_y

        return pid_x, pid_y

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------

    def _apply_prediction(
        self, dx: float, dy: float, tx: float, ty: float
    ) -> Tuple[float, float]:
        """
        简单线性预测：基于历史位置估计速度，预测未来位置。
        """
        if len(self._history) < 2:
            return dx, dy

        prev_tx, prev_ty = self._history[-1]
        vx = tx - prev_tx
        vy = ty - prev_ty

        pred_tx = tx + vx * self._pred_frames
        pred_ty = ty + vy * self._pred_frames

        cx = (self._history[-1][0] + tx) / 2  # 近似中心
        cy = (self._history[-1][1] + ty) / 2

        return pred_tx - cx, pred_ty - cy

    # ------------------------------------------------------------------
    # 重置
    # ------------------------------------------------------------------

    def reset(self):
        """重置所有状态"""
        self._ema_x = 0.0
        self._ema_y = 0.0
        self._ema_initialized = False
        self._pid_integral_x = 0.0
        self._pid_integral_y = 0.0
        self._pid_prev_error_x = 0.0
        self._pid_prev_error_y = 0.0
        self._pid_initialized = False
        self._history.clear()

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------

    @property
    def state(self) -> dict:
        return {
            "ema_x": round(self._ema_x, 4),
            "ema_y": round(self._ema_y, 4),
            "ema_initialized": self._ema_initialized,
            "pid_integral_x": round(self._pid_integral_x, 4),
            "pid_integral_y": round(self._pid_integral_y, 4),
            "pid_initialized": self._pid_initialized,
        }
