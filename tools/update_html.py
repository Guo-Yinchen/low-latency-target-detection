#!/usr/bin/env python3
"""Insert UDP URL JavaScript into index.html"""
import os

path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui", "templates", "index.html")
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# Find the SSE section marker
marker = "SSE 实时数据流"
idx = content.find(marker)
if idx < 0:
    print("ERROR: marker not found")
    exit(1)

# Find the <script> tag opening before this marker
script_start = content.rfind("<script>", 0, idx)
if script_start < 0:
    print("ERROR: script tag not found")
    exit(1)

# Find the end of the opening comment lines
line_start = content.rfind("\n", 0, idx)
script_header = content[script_start:line_start + 1]

# Build the new script header with UDP URL code
new_header = """    <script>
        // ============================================================
        // UDP URL 加载与复制
        // ============================================================

        async function loadUDPUrl() {
            try {
                const resp = await fetch("/api/udp_url");
                const data = await resp.json();
                document.getElementById("udp-url").textContent = data.url;
                document.getElementById("udp-obs-res").textContent = data.obs_resolution;
                document.getElementById("udp-obs-fps").textContent = data.obs_fps;
            } catch (e) {
                document.getElementById("udp-url").textContent = "无法获取地址";
                console.error("UDP URL load error:", e);
            }
        }
        loadUDPUrl();

        document.getElementById("btn-copy-udp").addEventListener("click", () => {
            const url = document.getElementById("udp-url").textContent;
            navigator.clipboard.writeText(url).then(() => {
                const toast = document.getElementById("copy-toast");
                toast.style.display = "block";
                setTimeout(() => { toast.style.display = "none"; }, 2000);
            }).catch(() => {
                const ta = document.createElement("textarea");
                ta.value = url;
                ta.style.position = "fixed"; ta.style.left = "-9999px";
                document.body.appendChild(ta);
                ta.select();
                document.execCommand("copy");
                document.body.removeChild(ta);
                const toast = document.getElementById("copy-toast");
                toast.style.display = "block";
                setTimeout(() => { toast.style.display = "none"; }, 2000);
            });
        });

        // ============================================================
        // SSE 实时数据流
        // ============================================================"""

content = content.replace(script_header, new_header)

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print("OK - UDP URL JavaScript inserted")
