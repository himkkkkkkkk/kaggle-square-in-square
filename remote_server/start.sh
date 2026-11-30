#!/bin/bash
cd /root/project/F5-TTS
# F5-TTS WebUI启动脚本
# 配置为8080端口，添加CSP头以兼容HTTPS反向代理

set -e

echo "================================="
echo "启动F5-TTS语音合成WebUI"
echo "================================="

export GRADIO_SERVER_NAME=0.0.0.0
export GRADIO_SERVER_PORT=8080

# 检查F5-TTS命令是否可用
if ! command -v f5-tts_infer-gradio &> /dev/null; then
    echo "错误: f5-tts_infer-gradio命令未找到"
    echo "请确保已安装F5-TTS包: pip install -e ."
    exit 1
fi

# 检查端口是否可用
if lsof -Pi :8080 -sTCP:LISTEN -t >/dev/null ; then
    echo "警告: 端口8080已被占用"
    echo "可以通过 --port 参数指定其他端口"
fi

echo "WebUI将在以下地址启动:"
echo "- 本地访问: http://localhost:8080"
echo "- 网络访问: http://$(hostname -I | awk '{print $1}'):8080"
echo ""
echo "启动参数:"
echo "- 端口: 8080"
echo "- 主机: 0.0.0.0"
echo "- API模式: 启用"
echo "- Root路径: / (可通过--root_path参数修改)"

# 启动WebUI
f5-tts_infer-gradio \
    --port 8080 \
    --host 0.0.0.0 \
    --api \
    --root_path "" \
    --inbrowser 

echo "WebUI已启动完成"
echo "按Ctrl+C停止服务"
