# 低延迟视觉目标检测与参数调试系统

> Low-Latency Visual Target Detection & Parameter Tuning Framework

## 项目定位

授权环境下的低延迟视觉目标检测实验框架，用于研究：

- **OBS 画面采集** → **UDP 低延迟视频传输** → **Raspberry Pi 5 接收**
- **Hailo AI HAT+ 40 TOPS 推理** → **YOLOv8 HEF 目标检测**
- **参数调试** → **延迟统计** → **Web UI 实时监控**

## 链路架构

```
PC / OBS → Custom FFmpeg Output → UDP MJPEG (mpjpeg container)
    ↓
Raspberry Pi 5 → FFmpeg 极限低延迟接收 → raw BGR frame
    ↓
FrameStore (容量=1, 只保留最新帧, frame_age_ms 监控)
    ↓
Hailo AI HAT+ 40 TOPS → YOLOv8 HEF 推理 (~12ms)
    ↓
YOLOv8 后处理 (NMS + 坐标解码)
    ↓
TargetSelector → 只锁 Enemy, Ally 完全忽略, 选最近中心
    ↓
ControlAlgorithm → PID + EMA + 独立XY死区 + 目标丢失衰减
    ↓
DryRunOutput → [DRY_RUN] 控制台输出
    ↓
Web UI → 实时状态 + 参数调试 + UDP URL 一键复制
```

---

## OBS 极限低延迟设置（PC 端）

### 1. 输出设置

```
OBS → Settings → Output → Advanced

Recording 标签:
  Type:              Custom Output (FFmpeg)
  FFmpeg Output Type: Output to URL
  File path or URL:  udp://<树莓派IP>:5000?pkt_size=1316
  Container Format:  mpjpeg
  Container MIME:    MIME multipart JPEG
  Video Encoder:     mjpeg - MJPEG Motion JPEG 默认编码器
  Audio:             disabled (不勾选)
```

> **URL 获取方式**: 启动 RPi5 端后，浏览器打开 `http://<树莓派IP>:8080`，页面顶部直接复制推流地址。

### 2. 视频编码参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| **分辨率** | `1280x720@60` | OBS 重新缩放输出 |
| **编码器** | `mjpeg` | MJPEG Motion JPEG |
| **码率控制** | `3000 Kbps` | CBR-like through maxrate |
| **关键帧间隔** | `20` | OBS keyint=60 |
| **编码器参数** | `rc-lookahead=0 keyint=60 min-keyint=60 scenecut=0 vb-maxrate=3500 vb-bufsize=700` | 低延迟参数 |

### 3. 视频输入设置

```
OBS → Settings → Video

  Base (Canvas) Resolution:  1920x1080  (或你的显示器分辨率)
  Output (Scaled) Resolution: 1280x720
  Common FPS Values:          60
```

### 4. 接收端配置

```bash
# 环境变量覆盖
export LLTD_STREAM_STREAM_URL="udp://0.0.0.0:5000?fifo_size=1000000&overrun_nonfatal=1"
export LLTD_STREAM_FRAME_WIDTH=1280
export LLTD_STREAM_FRAME_HEIGHT=720
export LLTD_STREAM_EXPECTED_FPS=60
export LLTD_STREAM_SOURCE_CODEC=mjpeg
export LLTD_TARGET_TARGET_CLASS=Enemy
export LLTD_TARGET_SELECTION_STRATEGY=nearest_center
```

---

## 快速开始

### 1. 安装依赖

**Raspberry Pi 5（接收端）:**
```bash
# 系统依赖
sudo apt install ffmpeg hailort

# Python 依赖
pip install numpy opencv-python-headless flask flask-sock
```

**PC（发送端）:**
- 安装 OBS Studio + NVIDIA 驱动
- 不需要 Python 环境

### 2. 运行

**接收端（RPi 5 + Hailo）:**
```bash
# 本地测试模式（无需 PC/OBS）
python main.py --local-test

# 生产模式（等待 OBS UDP 推流）
python main.py
```

**发送端（PC）:**
1. 打开 OBS Studio
2. 按上述「OBS 极限低延迟设置」配置
3. 点击「Start Recording」开始推流

### 3. 打开 Web UI

浏览器访问 `http://<树莓派IP>:8080`

页面顶部显示可一键复制的 UDP 推流地址。

---

## FFmpeg 接收命令

接收端使用的极限低延迟 FFmpeg 命令：

```bash
ffmpeg \
  -hide_banner \
  -loglevel warning \
  -fflags nobuffer \
  -flags low_delay \
  -avioflags direct \
  -framedrop \
  -probesize 32 \
  -analyzeduration 0 \
  -i "udp://0.0.0.0:5000?fifo_size=100000&overrun_nonfatal=1" \
  -an \
  -vf scale=960:540 \
  -pix_fmt bgr24 \
  -f rawvideo \
  pipe:1
```

| 参数 | 低延迟意义 |
|------|-----------|
| `-fflags nobuffer` | 输入层不缓冲 |
| `-flags low_delay` | 全局低延迟标志 |
| `-avioflags direct` | 直通 IO，减少缓冲 |
| `-framedrop` | 解码跟不上时允许丢帧 |
| `-probesize 32` | 最小探测（默认 5MB） |
| `fifo_size=100000` | UDP 接收缓冲 100KB |
| `overrun_nonfatal=1` | 缓冲区溢出时不退出 |
| `-pix_fmt bgr24` | 直接输出 BGR（OpenCV 原生） |
| `pipe:1` | stdout 输出给 Python |

---

## API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web UI 仪表盘 |
| `/api/state` | GET | 完整管道状态 |
| `/api/config` | GET/POST | 查看/热更新配置 |
| `/api/udp_url` | GET | 获取 UDP 推流地址（含本机有线IP） |
| `/api/stream` | GET | SSE 实时数据流 |
| `/health` | GET | 健康检查 |

---

## 注意事项

1. **v1 默认 dry_run=True**: 仅打印 move_x/move_y，不控制真实鼠标
2. **默认后端是 Hailo AI HAT**: 不使用 CPU YOLO
3. **OBS 必须用 h264_nvenc**: 软件编码延迟不可接受
4. **UDP URL 中 `?pkt_size=1316`**: 必须与 OBS 设置一致
5. **FrameStore 容量=1**: 不积压旧帧，始终取最新帧
