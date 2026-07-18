#!/bin/bash
# record_demo.sh — Record demo topics for later replay
# Usage: bash scripts/record_demo.sh

ros2 bag record \
    /xpworld/camera/rgb \
    /xpworld/camera/depth \
    /xpworld/lidar/scan \
    /xpworld/perception/detections \
    /xpworld/fusion/bev_detections \
    /xpworld/fusion/bev_image \
    /xpworld/tracker/tracks \
    /xpworld/world_model/predictions \
    /xpworld/risk/assessments \
    /xpworld/control/state \
    -o xpworld_demo_$(date +%Y%m%d_%H%M%S)
