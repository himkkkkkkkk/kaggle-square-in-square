#!/bin/bash
# 强制交互式 bash 加载 conda 配置
[[ $- != *i* ]] && exec /bin/bash -i "$0" "$@"

set -e


# ===================== 配置项 =====================
# SSH 配置
SSHD_LOG="/root/sshd_running.log"
# JupyterLab 配置
JUPYTER_TOKEN="${TOKEN:-494TSkrk8p}"
JUPYTER_DIR="/"

# ===================== 初始化操作 =====================
# 创建日志文件
mkdir -p /root/.cache /root/.config
touch ${SSHD_LOG} /root/jupyter_running.log /root/vnc_running.log

# ===================== 启动服务 =====================
# 1. 启动 SSH 服务
echo "启动 SSH 服务..."
/usr/sbin/sshd -D -E "${SSHD_LOG}" &
sleep 2  # 等待服务初始化

# 2. 启动 JupyterLab（已激活 Conda 环境）
echo "启动 JupyterLab（令牌：${JUPYTER_TOKEN}）..."
nohup jupyter lab \
    --notebook-dir="${JUPYTER_DIR}" \
    --allow-root \
    --no-browser \
    --NotebookApp.token="${JUPYTER_TOKEN}" \
    --ip=0.0.0.0 > /root/jupyter_running.log 2>&1 &
sleep 3  # 等待服务初始化

echo "=======================================================\n"

# 阻塞进程（保持容器运行，监控日志）
tail -f /root/sshd_running.log /root/jupyter_running.log 2>/dev/null
