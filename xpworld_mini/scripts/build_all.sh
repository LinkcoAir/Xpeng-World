#!/bin/bash
# build_all.sh — Build all packages
cd ~/xpworld_ws
colcon build --symlink-install --packages-up-to xpworld_control xpworld_cloud
echo "Build complete!"
