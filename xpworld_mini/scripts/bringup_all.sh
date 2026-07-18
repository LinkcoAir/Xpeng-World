#!/bin/bash
# bringup_all.sh — Launch all XP World Mini nodes
# Usage: bash scripts/bringup_all.sh

set -e

WS_DIR=~/xpworld_ws
source /opt/ros/humble/setup.bash
source $WS_DIR/install/setup.bash

echo "============================================"
echo "  XP World Mini — Full System Bringup"
echo "============================================"

# ---- Start sensors ----
echo "[1/8] Starting camera..."
ros2 run xpworld_camera camera_node &
sleep 2

echo "[2/8] Starting LiDAR..."
ros2 run xpworld_lidar lidar_node &
sleep 2

# ---- Start perception ----
echo "[3/8] Starting object detector..."
ros2 run xpworld_perception detector_node &
sleep 3

# ---- Start fusion ----
echo "[4/8] Starting sensor fusion..."
ros2 run xpworld_fusion fusion_node &
sleep 2

# ---- Start tracking ----
echo "[5/8] Starting multi-object tracker..."
ros2 run xpworld_tracker tracker_node &
sleep 2

# ---- Start world model ----
echo "[6/8] Starting world model inference..."
ros2 run xpworld_world_model inference_node &
sleep 3

# ---- Start risk assessment ----
echo "[7/8] Starting risk assessment..."
ros2 run xpworld_risk risk_node &
sleep 1

# ---- Start control ----
echo "[8/8] Starting motion control..."
ros2 run xpworld_control control_node &
sleep 1

# ---- Start cloud services ----
echo "Starting cloud uploader..."
ros2 run xpworld_cloud cloud_uploader &

echo ""
echo "============================================"
echo "  All nodes started!"
echo "  Press Ctrl+C to stop everything"
echo "============================================"

# Wait for Ctrl+C
trap "kill 0; exit 0" SIGINT SIGTERM
wait
