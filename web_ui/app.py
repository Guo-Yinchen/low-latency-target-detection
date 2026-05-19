"""
Web UI —— 实时状态监控与参数调试面板。

使用 Flask + Server-Sent Events (SSE) 推送实时数据。
支持通过 shutdown_event 从外部安全停止服务器。
v2: 添加实时帧预览、接收器状态监控、流参数配置。
"""

import json
import time
import socket
import logging
import threading
from typing import Optional
from io import BytesIO

from flask import Flask, render_template, request, jsonify, Response, send_file

from config.settings import get_config, update_config, config_to_dict
from pipeline import Pipeline

logger = logging.getLogger("web_ui")

app = Flask(__name__)

# 全局 pipeline 引用（由 main 注入）
_pipeline: Optional[Pipeline] = None
_pipeline_lock = threading.Lock()

# 有线网卡 IP（由 main.py 注入）
_wired_ip: str = "未知"

# 服务器关闭事件
_shutdown_event = threading.Event()
_server_instance = None


def set_pipeline(pipeline: Pipeline):
    """注入 pipeline 实例"""
    global _pipeline
    with _pipeline_lock:
        _pipeline = pipeline


def set_wired_ip(ip: str):
    """设置有线网卡 IP"""
    global _wired_ip
    _wired_ip = ip


def get_pipeline() -> Optional[Pipeline]:
    with _pipeline_lock:
        return _pipeline


def get_wired_ip() -> str:
    return _wired_ip


def shutdown_web_ui():
    """从外部安全停止 Web UI 服务器"""
    global _shutdown_event, _server_instance
    _shutdown_event.set()
    if _server_instance is not None:
        try:
            _server_instance.shutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 页面路由
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """主仪表盘"""
    return render_template("index.html")


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------

@app.route("/api/state")
def api_state():
    """获取完整管道状态"""
    pipeline = get_pipeline()
    if pipeline is None:
        return jsonify({"error": "Pipeline not initialized"}), 503
    return jsonify(pipeline.get_full_state())


@app.route("/api/config")
def api_config():
    """获取当前配置"""
    cfg = get_config()
    return jsonify(config_to_dict(cfg))


@app.route("/api/config", methods=["POST"])
def api_config_update():
    """热更新配置"""
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    try:
        update_config(**data)
        cfg = get_config()
        return jsonify({"status": "ok", "config": config_to_dict(cfg)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/stats")
def api_stats():
    """仅返回统计信息"""
    pipeline = get_pipeline()
    if pipeline is None:
        return jsonify({"error": "Pipeline not initialized"}), 503

    state = pipeline.get_full_state()
    return jsonify({
        "pipeline": state.get("pipeline", {}),
        "engine": state.get("engine", {}),
        "frame_buffer": state.get("frame_buffer", {}),
    })


# ---------------------------------------------------------------------------
# SSE 实时推送
# ---------------------------------------------------------------------------

@app.route("/api/stream")
def api_stream():
    """Server-Sent Events 实时状态流"""

    def event_stream():
        while True:
            pipeline = get_pipeline()
            if pipeline:
                data = json.dumps(pipeline.get_full_state())
                yield f"data: {data}\n\n"
            time.sleep(0.033)  # ~30fps

    return Response(
        event_stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.route("/api/udp_url")
def api_udp_url():
    """获取 UDP 推流地址（OBS 设置用）"""
    cfg = get_config()
    ip = get_wired_ip()
    return jsonify({
        "url": f"udp://{ip}:5000?pkt_size=1316",
        "stream_url": cfg.stream.stream_url,
        "ip": ip,
        "port": 5000,
        "pkt_size": cfg.stream.pkt_size,
        "obs_resolution": f"{cfg.stream.frame_width}x{cfg.stream.frame_height}",
        "obs_fps": cfg.stream.expected_fps,
        "codec": cfg.stream.source_codec,
        "transport": cfg.stream.source_transport,
    })


# ---------------------------------------------------------------------------
# 实时帧预览
# ---------------------------------------------------------------------------

@app.route("/api/frame")
def api_frame():
    """
    返回最新帧的 JPEG 预览图。
    浏览器通过 <img src="/api/frame"> 或 fetch 轮询获取。
    """
    try:
        pipeline = get_pipeline()
        if pipeline is None:
            return Response("Pipeline not initialized", status=503)

        if not hasattr(pipeline, '_frame_store') or pipeline._frame_store is None:
            return Response("FrameStore not available", status=503)

        frame, age_ms = pipeline._frame_store.get_with_age()
        if frame is None:
            import numpy as np
            import cv2
            placeholder = np.zeros((360, 640, 3), dtype=np.uint8)
            placeholder[:, :] = (30, 30, 50)
            cv2.putText(placeholder, "Waiting for video...", (120, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            success, buf = cv2.imencode(".jpg", placeholder)
            if not success:
                return Response("No frame", status=204)
            return send_file(BytesIO(buf.tobytes()), mimetype="image/jpeg", max_age=0)

        import cv2
        preview_w = 640
        preview_h = int(frame.shape[0] * (preview_w / frame.shape[1]))
        preview = cv2.resize(frame, (preview_w, preview_h))

        # 十字准星
        h, w = preview.shape[:2]
        cv2.line(preview, (w // 2, 0), (w // 2, h), (100, 100, 100), 1)
        cv2.line(preview, (0, h // 2), (w, h // 2), (100, 100, 100), 1)

        # 目标标记
        state = pipeline.pipeline_state
        if state.get("target_detected") and frame.shape[1] > 0:
            tx = int(state.get("target_x", 0) * preview_w / frame.shape[1])
            ty = int(state.get("target_y", 0) * preview_h / frame.shape[0])
            cv2.drawMarker(preview, (tx, ty), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(preview,
                        f"{state.get('target_class', '')} {state.get('target_conf', 0):.2f}",
                        (tx + 15, ty - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 帧龄叠加
        cv2.putText(preview, f"age:{age_ms:.0f}ms",
                    (10, preview_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        success, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not success:
            return Response("JPEG encode failed", status=500)

        return send_file(BytesIO(buf.tobytes()), mimetype="image/jpeg", max_age=0)

    except ImportError as e:
        logger.error("OpenCV import error: %s", e)
        return Response(f"OpenCV not available: {e}", status=503)
    except Exception as e:
        logger.error("Frame preview error: %s", e, exc_info=True)
        return Response(f"Preview error: {e}", status=500)


# ---------------------------------------------------------------------------
# 接收器详情
# ---------------------------------------------------------------------------

@app.route("/api/receiver")
def api_receiver():
    """获取 UDP 接收器详细状态"""
    pipeline = get_pipeline()
    if pipeline is None:
        return jsonify({"error": "Pipeline not initialized"}), 503

    state = pipeline.get_full_state()
    receiver = state.get("receiver", {})
    return jsonify({
        "receiver": receiver,
        "stream_config": {
            "stream_url": get_config().stream.stream_url,
            "input_format": get_config().stream.input_format,
            "output_width": get_config().stream.output_width,
            "output_height": get_config().stream.output_height,
            "output_pix_fmt": get_config().stream.output_pix_fmt,
            "fifo_size": get_config().stream.fifo_size,
            "probesize": get_config().stream.probesize,
            "analyzeduration": get_config().stream.analyzeduration,
            "reconnect": get_config().stream.reconnect,
        },
    })


# ---------------------------------------------------------------------------
# 健康检查
# ---------------------------------------------------------------------------

@app.route("/health")
def health():
    pipeline = get_pipeline()
    if pipeline is None:
        return jsonify({"status": "not_initialized"}), 503
    return jsonify({
        "status": "running" if pipeline.is_running else "stopped",
        "pipeline": pipeline.pipeline_state,
    })


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def run_web_ui(pipeline: Pipeline, host: str = None, port: int = None):
    """
    在后台线程启动 Web UI。

    Args:
        pipeline: Pipeline 实例
        host: 绑定地址
        port: 绑定端口
    """
    global _server_instance

    cfg = get_config().web_ui
    host = host or cfg.host
    port = port or cfg.port

    set_pipeline(pipeline)

    # 禁用 Flask 的 access log 刷屏
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.WARNING)

    # 使用 make_server 获取可停止的服务器实例
    try:
        from werkzeug.serving import make_server

        _server_instance = make_server(
            host, port, app,
            threaded=True,
        )
        # 设置 SO_REUSEADDR 防止重启时端口占用
        _server_instance.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        logger.info(f"Web UI started at http://{host}:{port}")
        _server_instance.serve_forever()

    except OSError as e:
        if "Address already in use" in str(e):
            logger.error(
                f"Port {port} is already in use. "
                f"Run: fuser -k {port}/tcp  to free it, "
                f"or use --web-port <port> to change."
            )
        else:
            logger.error(f"Failed to start Web UI: {e}")
    except Exception as e:
        logger.error(f"Web UI error: {e}")


def start_web_ui_thread(pipeline: Pipeline, wired_ip: str = "") -> threading.Thread:
    """在独立线程中启动 Web UI（非 daemon，保持存活）"""
    global _shutdown_event
    _shutdown_event.clear()
    if wired_ip:
        set_wired_ip(wired_ip)
    thread = threading.Thread(
        target=run_web_ui,
        args=(pipeline,),
        daemon=False,
        name="web-ui",
    )
    thread.start()
    return thread
