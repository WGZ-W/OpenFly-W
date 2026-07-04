#!/bin/bash
# run_airsim_gpu2_final.sh —— 专为你的 4×A6000 + ASPEED 服务器定制

TARGET_GPU_BUS="8a:00.0"  # ← GPU 2 的 BusID（来自 lspci）
DISPLAY_NUM=1

# 1. 生成精准 Xorg 配置（关键：禁用自动探测 + 指定 BusID）
XCONF=$(mktemp)
cat > "$XCONF" <<EOF
Section "ServerFlags"
    Option "AutoAddGPU" "false"        # 禁止自动添加 GPU（绕过 ASPEED）
    Option "AllowEmptyInput" "true"
    Option "IgnoreABI" "true"
EndSection

Section "Device"
    Identifier     "AirSimGPU"
    Driver         "nvidia"
    BusID          "PCI:$TARGET_GPU_BUS"  # 必须是 xx:xx:x 格式
    Option         "UseDisplayDevice" "none"
EndSection

Section "Screen"
    Identifier     "AirSimScreen"
    Device         "AirSimGPU"
    DefaultDepth   24
    SubSection     "Display"
        Depth       24
        Virtual     1280 720
    EndSubSection
EndSection

Section "InputDevice"
    Identifier     "Keyboard0"
    Driver         "kbd"
EndSection

Section "ServerLayout"
    Identifier     "AirSimLayout"
    Screen         "AirSimScreen"
    InputDevice    "Keyboard0"
EndSection
EOF

echo "[INFO] Generated Xorg config for GPU at $TARGET_GPU_BUS"
echo "[DEBUG] Config:"
cat "$XCONF"

# 2. 启动 X Server（带详细日志）
echo "[INFO] Starting X Server on :$DISPLAY_NUM..."
sudo /usr/lib/xorg/Xorg :$DISPLAY_NUM \
  -config "$XCONF" \
  -logfile /tmp/Xorg.airsim.log \
  -sharevts -novtswitch -nolisten tcp &

X_PID=$!
trap "kill $X_PID 2>/dev/null; rm -f $XCONF" EXIT

# 3. 等待并验证
sleep 5

if xrandr --listproviders -d :$DISPLAY_NUM &>/dev/null; then
    echo "[SUCCESS] X Server started on GPU $TARGET_GPU_BUS"
    echo "→ Launching AirSim bridge..."

    # 4. 启动 AirSim（绑定到新 X Server）
    DISPLAY=:$DISPLAY_NUM \
    __NV_PRIME_RENDER_OFFLOAD=1 \
    __GLX_VENDOR_LIBRARY_NAME=nvidia \
    python scripts/sim/airsim_bridge.py "$@"

else
    echo "[ERROR] X Server failed. Last 20 lines of log:"
    tail -20 /tmp/Xorg.airsim.log
    exit 1
fi