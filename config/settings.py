"""
全局配置模块 —— 所有可调参数集中于此。

修改方式：
  - 直接编辑此文件中的默认值
  - 通过 Web UI 运行时热更新（受支持参数）
  - 通过环境变量覆盖（前缀 LLTD_）

OBS 推流设置 (PC 端):
  输出模式: 高级 → 录制 → 自定义输出 FFmpeg
  FFmpeg 输出类型: 输出到 URL
  URL: udp://192.168.50.2:5000?pkt_size=1316
  容器格式: mpjpeg (MIME multipart JPEG)
  视频码率: 3000 Kbps
  关键帧间隔: 20
  重新缩放输出: 1280x720
  视频编码器: mjpeg - MJPEG Motion JPEG
  编码器参数: rc-lookahead=0 keyint=60 min-keyint=60 scenecut=0 vb-maxrate=3500 vb-bufsize=700
"""

import os
import json
import threading
from dataclasses import dataclass, field, asdict
from typing import List, Optional


# ============================================================
# 各个配置组
# ============================================================

@dataclass
class StreamSettings:
    """OBS UDP MJPEG/mpjpeg 视频流参数（OBS PC → RPi5 + Hailo AI HAT）"""

    # ── 流地址 ──
    stream_url: str = "udp://0.0.0.0:5000?fifo_size=8000000&buffer_size=4194304&overrun_nonfatal=1&timeout=5000000"
    # OBS 推流源分辨率
    frame_width: int = 1280
    frame_height: int = 720
    expected_fps: int = 60
    # 传输 / 编码
    source_codec: str = "mjpeg"             # OBS 端使用的编码
    source_transport: str = "udp"           # 传输协议
    pkt_size: int = 1316                    # OBS 端 UDP 包大小

    # ── 接收端 UDP 缓冲（字节）──
    fifo_size: int = 8000000                # 接收 FIFO（8MB，容纳完整MJPEG帧）
    overrun_nonfatal: bool = True           # 溢出不崩溃

    # ── FFmpeg 低延迟解码参数 ──
    probesize: int = 500000                 # 探测足够数据找到首帧JPEG SOI
    analyzeduration: int = 0                # 不分析时长
    # 接收端输入格式：mjpeg 按JPEG SOI/EOI标记分帧，比mpjpeg(MIME边界)更稳健
    # UDP分片可能导致MIME边界断裂，mjpeg方式直接找JPEG帧头更可靠
    input_format: str = "mjpeg"

    # ── 接收端输出（给推理）──
    output_width: int = 1280                # 输出帧宽（通常与源一致）
    output_height: int = 720                # 输出帧高
    output_pix_fmt: str = "bgr24"           # OpenCV 原生格式

    # ── 重连设置 ──
    reconnect: bool = True                  # 断流自动重连
    reconnect_delay_sec: float = 1.0        # 重连间隔
    max_reconnect_attempts: int = 0         # 0=无限重连


# ---- 兼容旧名 ----
UDPSettings = StreamSettings


@dataclass
class HailoSettings:
    """Hailo AI HAT+ 推理参数"""
    hef_path: str = "models/best_h10h.hef"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45             # NMS IoU 阈值
    nms_iou_threshold: float = 0.45         # 别名
    max_boxes: int = 100
    batch_size: int = 1
    input_width: int = 640
    input_height: int = 640
    # Hailo 设备超时（秒），0=无限等待
    device_timeout: float = 30.0
    # 性能统计窗口大小（帧数）
    perf_window_size: int = 100
    # 推理跳帧：1=每帧推理, 2=隔一帧, 0=不限制（由主循环控制）
    inference_skip: int = 1
    max_inference_fps: float = 0.0          # 0=不限制, >0=限制最大推理FPS


@dataclass
class TargetSettings:
    """目标过滤与选择参数"""
    # ── 类别定义 ──
    enemy_class_id: int = 0
    enemy_class_name: str = "Enemy"
    ally_class_id: int = 1
    ally_class_name: str = "Ally"
    class_names: List[str] = field(default_factory=lambda: ["Enemy", "Ally"])
    target_class: str = "Enemy"             # 只锁定此类

    # ── 选择策略 ──
    # "largest" / "highest_conf" / "nearest_center"
    selection_strategy: str = "nearest_center"

    # ── 过滤参数 ──
    edge_margin: int = 10                   # 忽略画面边缘的目标（像素）
    min_area_pct: float = 0.5               # 最小目标面积占比（%）
    max_area_pct: float = 90.0              # 最大目标面积占比（%）
    # head_offset / aim_offset（像素，用于调整瞄准点）
    head_offset_y: float = -10.0            # 瞄准点 Y 偏移（负=上方）
    aim_offset_x: float = 0.0               # 瞄准点 X 偏移


@dataclass
class ControlSettings:
    """控制算法参数 —— 全部可调，不写死"""

    # ── 死区（像素，独立 XY）──
    deadzone_x: float = 8.0
    deadzone_y: float = 8.0

    # ── 增益 / 灵敏度 ──
    aim_gain_x: float = 0.8
    aim_gain_y: float = 0.8

    # ── 单帧最大移动量（像素单位）──
    max_move_x: float = 80.0
    max_move_y: float = 60.0

    # ── EMA 平滑（alpha：1=瞬间响应, 0=完全不动）──
    ema_alpha: float = 0.45

    # ── PID 参数（叠加在 EMA 输出之上）──
    pid_kp: float = 0.15
    pid_ki: float = 0.005
    pid_kd: float = 0.02

    # ── 目标丢失衰减（每帧乘以该系数，0=立即归零, 1=保持不动）──
    lost_target_decay: float = 0.70

    # ── 反作用力阻力（0=关闭）──
    resistance_gain: float = 0.0

    # ── 预测超前量（帧数，0=关闭）──
    prediction_frames: int = 0

    # ── 兼容旧字段名 ──
    @property
    def sensitivity_x(self) -> float:
        return self.aim_gain_x

    @sensitivity_x.setter
    def sensitivity_x(self, v: float):
        self.aim_gain_x = v

    @property
    def sensitivity_y(self) -> float:
        return self.aim_gain_y

    @sensitivity_y.setter
    def sensitivity_y(self, v: float):
        self.aim_gain_y = v

    @property
    def deadzone_px(self) -> float:
        return max(self.deadzone_x, self.deadzone_y)

    @deadzone_px.setter
    def deadzone_px(self, v: float):
        self.deadzone_x = v
        self.deadzone_y = v

    @property
    def smoothing_factor(self) -> float:
        return 1.0 - self.ema_alpha

    @smoothing_factor.setter
    def smoothing_factor(self, v: float):
        self.ema_alpha = max(0.0, min(1.0, 1.0 - v))

    @property
    def max_move_per_frame(self) -> float:
        return max(self.max_move_x, self.max_move_y)

    @max_move_per_frame.setter
    def max_move_per_frame(self, v: float):
        self.max_move_x = v
        self.max_move_y = v


@dataclass
class WebUISettings:
    """Web UI 参数"""
    host: str = "0.0.0.0"
    port: int = 8080
    update_interval_ms: int = 33            # ~30 fps
    enable_debug_api: bool = True


@dataclass
class DebugSettings:
    """调试与备用后端参数"""
    use_cpu_backend: bool = False           # ⚠ 默认 False，使用 Hailo
    cpu_model_path: str = ""
    save_debug_frames: bool = False
    debug_frame_dir: str = "debug_frames"
    log_level: str = "INFO"
    measure_latency: bool = True
    latency_log_interval: int = 60          # 每 N 帧打印一次详细延迟
    # 详细日志模式（每帧打印）
    verbose_frame_log: bool = False


# ============================================================
# 顶层 Config
# ============================================================

@dataclass
class Config:
    stream: StreamSettings = field(default_factory=StreamSettings)
    hailo: HailoSettings = field(default_factory=HailoSettings)
    target: TargetSettings = field(default_factory=TargetSettings)
    control: ControlSettings = field(default_factory=ControlSettings)
    web_ui: WebUISettings = field(default_factory=WebUISettings)
    debug: DebugSettings = field(default_factory=DebugSettings)
    # 全局标志
    dry_run: bool = True                    # ⚠ v1 必须 True，仅打印 move_x/move_y
    role: str = "receiver"                  # "sender" 或 "receiver"

    # ── 兼容旧代码的 udp 别名 ──
    @property
    def udp(self):
        return self.stream

    @udp.setter
    def udp(self, v):
        self.stream = v


# ============================================================
# 全局单例 & 线程安全更新
# ============================================================

_config: Optional[Config] = None
_config_lock = threading.Lock()


def get_config() -> Config:
    """获取全局配置单例（线程安全）"""
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = Config()
                _apply_env_overrides(_config)
    return _config


def update_config(**kwargs) -> Config:
    """
    运行时热更新配置。
    支持嵌套路径，如 update_config(stream__port=5001, hailo__confidence_threshold=0.6)
    """
    global _config
    cfg = get_config()
    with _config_lock:
        for key, value in kwargs.items():
            if "__" in key:
                group, field = key.split("__", 1)
                if hasattr(cfg, group):
                    grp = getattr(cfg, group)
                    if hasattr(grp, field):
                        setattr(grp, field, value)
            elif hasattr(cfg, key):
                setattr(cfg, key, value)
    return cfg


def reset_config():
    """重置为默认配置"""
    global _config
    with _config_lock:
        _config = Config()
        _apply_env_overrides(_config)


def _apply_env_overrides(cfg: Config):
    """从环境变量 LLTD_<SECTION>_<FIELD> 覆盖配置"""
    for grp_name, grp in [
        ("STREAM", cfg.stream), ("HAILO", cfg.hailo),
        ("TARGET", cfg.target), ("CONTROL", cfg.control),
        ("WEB", cfg.web_ui), ("DEBUG", cfg.debug)
    ]:
        for fld in grp.__dataclass_fields__:
            env_key = f"LLTD_{grp_name}_{fld.upper()}"
            val = os.environ.get(env_key)
            if val is not None:
                fld_type = type(getattr(grp, fld))
                if fld_type == bool:
                    setattr(grp, fld, val.lower() in ("1", "true", "yes"))
                elif fld_type == list:
                    setattr(grp, fld, json.loads(val))
                else:
                    setattr(grp, fld, fld_type(val))


def config_to_dict(cfg: Config) -> dict:
    """将 Config 序列化为可 JSON 的字典"""
    d = asdict(cfg)
    return d


def config_from_dict(d: dict) -> Config:
    """从字典恢复 Config"""
    return Config(
        stream=StreamSettings(**d.get("stream", d.get("udp", {}))),
        hailo=HailoSettings(**d.get("hailo", {})),
        target=TargetSettings(**d.get("target", {})),
        control=ControlSettings(**d.get("control", {})),
        web_ui=WebUISettings(**d.get("web_ui", {})),
        debug=DebugSettings(**d.get("debug", {})),
        dry_run=d.get("dry_run", True),
        role=d.get("role", "receiver"),
    )
