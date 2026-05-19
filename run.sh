#!/usr/bin/env bash
# ============================================================
# 低延迟目标检测系统 —— 自动启动脚本
# 
# 功能:
#   - 使用 sudo 权限运行（Hailo 设备 + UDP 端口需要）
#   - 自动清理旧进程和端口占用
#   - 启动接收端管道 + Web UI
#
# 用法:
#   ./run.sh            # 默认 Hailo 接收端
#   ./run.sh --cpu      # CPU 调试模式
#   ./run.sh --local    # 本地测试（无需 OBS 推流）
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SUDO_PASS="000818"
PYTHON="$(which python3 || which python)"
UDP_PORT=5000
WEB_PORT=8080

echo "============================================================"
echo "  低延迟视觉目标检测系统 — 自动启动脚本"
echo "============================================================"
echo "  Script dir:  $SCRIPT_DIR"
echo "  Python:      $PYTHON"
echo "  UDP port:    $UDP_PORT"
echo "  Web UI port: $WEB_PORT"
echo "============================================================"

# ── 1. 清理旧进程 ──
echo ""
echo "[1/5] Cleaning up old processes..."

# 杀掉占用端口的进程
for port in $UDP_PORT $WEB_PORT; do
    if ss -tuln 2>/dev/null | grep -q ":$port "; then
        echo "  Port $port is in use, killing..."
        echo "$SUDO_PASS" | sudo -S fuser -k ${port}/udp 2>/dev/null || true
        echo "$SUDO_PASS" | sudo -S fuser -k ${port}/tcp 2>/dev/null || true
    fi
done

# 杀掉旧的 python/ffmpeg 进程
pkill -f "main.py" 2>/dev/null || true
pkill -f "ffmpeg.*udp://0.0.0.0:$UDP_PORT" 2>/dev/null || true
sleep 1

echo "  Cleanup done."

# ── 2. 设置系统 UDP 缓冲区 ──
echo ""
echo "[2/5] Setting system UDP buffer limits..."
echo "$SUDO_PASS" | sudo -S sysctl -w net.core.rmem_default=33554432 net.core.rmem_max=67108864 2>/dev/null
echo "  ✓ UDP buffer: rmem_default=32MB rmem_max=64MB"

# ── 3. 检查 OBS 推流是否可达 ──
echo ""
echo "[3/5] Checking UDP port availability..."
# 等待端口释放
sleep 0.5
if ss -tuln 2>/dev/null | grep -q ":$UDP_PORT "; then
    echo "  ⚠ WARNING: Port $UDP_PORT still in use!"
else
    echo "  ✓ UDP port $UDP_PORT available"
fi

# ── 4. 检查 Hailo 设备 ──
echo ""
echo "[4/5] Checking Hailo device..."
if echo "$SUDO_PASS" | sudo -S ls /dev/hailo* 2>/dev/null; then
    echo "  ✓ Hailo device found"
else
    echo "  ⚠ Hailo device not found — will try anyway (may fallback to CPU)"
fi

# ── 5. 检查依赖 ──
echo ""
echo "[5/5] Checking dependencies..."
if ! command -v ffmpeg &>/dev/null; then
    echo "  ✗ ffmpeg not found! Installing..."
    echo "$SUDO_PASS" | sudo -S apt-get update -qq
    echo "$SUDO_PASS" | sudo -S apt-get install -y -qq ffmpeg
fi
echo "  ✓ ffmpeg: $(ffmpeg -version 2>&1 | head -1)"

# 检查 Python 包
echo "  Checking Python packages..."
$PYTHON -c "import numpy; print('  ✓ numpy', numpy.__version__)" 2>/dev/null || {
    echo "  ✗ numpy not found, installing..."
    $PYTHON -m pip install numpy --quiet
}
$PYTHON -c "import flask; print('  ✓ flask', flask.__version__)" 2>/dev/null || {
    echo "  ✗ flask not found, installing..."
    $PYTHON -m pip install flask --quiet
}

# ── 6. 解析参数并启动 ──
echo ""
echo "[6/6] Starting pipeline..."

ARGS=()
USE_SUDO=false

case "${1:-}" in
    --cpu|--cpu-debug)
        echo "  Mode: CPU Debug"
        ARGS+=(--cpu-debug)
        ;;
    --local|--local-test)
        echo "  Mode: Local Test (no OBS required)"
        ARGS+=(--local-test)
        ;;
    --web-only)
        echo "  Mode: Web UI only"
        ARGS+=(--web-only)
        ;;
    "")
        echo "  Mode: Hailo Receiver (default)"
        USE_SUDO=true
        ;;
    *)
        echo "  Mode: Custom args: $*"
        ARGS+=("$@")
        ;;
esac

# Hailo 模式需要 sudo
if $USE_SUDO; then
    echo ""
    echo "  Starting with sudo (Hailo device access required)..."
    echo "============================================================"
    echo ""
    echo "$SUDO_PASS" | sudo -S "$PYTHON" main.py "${ARGS[@]}"
else
    echo ""
    echo "  Starting without sudo..."
    echo "============================================================"
    echo ""
    "$PYTHON" main.py "${ARGS[@]}"
fi
