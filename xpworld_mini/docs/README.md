# XP World Mini — 基于多模态世界模型的未知风险预测智能驾驶原型系统

## 项目概述

XP World Mini 是一个缩小版的物理AI智能驾驶原型系统，核心创新在于：
不满足于"看见障碍物"，而是构建一个能预测未来3秒、理解人类行为意图的**世界模型**。

## 系统架构

```
摄像头 + 激光雷达 + IMU
        ↓
  多模态感知融合 (YOLO + BEV)
        ↓
  多目标追踪 (Kalman + IoU)
        ↓
  ★ 世界模型 (Transformer 时序预测) ← 核心创新
        ↓
  风险预测 (TTC + 社会交互)
        ↓
  运动控制 (三级响应)
        ↓
  车云协同学习 (OTA)
```

## 快速开始

1. 安装依赖: `pip install -r requirements.txt`
2. 构建: `bash scripts/build_all.sh`
3. 训练模型: `python src/xpworld_world_model/xpworld_world_model/train.py`
4. 启动云端: `bash scripts/start_cloud_server.sh`
5. 启动全系统: `bash scripts/bringup_all.sh`

## 目录结构

参见项目根目录下的 `src/` 文件夹，共9个ROS2功能包。
