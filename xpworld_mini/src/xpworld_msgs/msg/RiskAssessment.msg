# 单个目标的风险评估
int32 track_id              # 追踪ID
string object_class         # 目标类别
float32 risk_score          # 风险评分 0.0-1.0
float32 ttc                 # 碰撞时间（秒），inf表示无碰撞
float32 min_distance        # 最小接近距离（米）
string reasoning            # 可解释推理理由
float32 object_speed        # 目标速度 m/s
float32 object_heading      # 目标运动方向（弧度）
int32 risk_level            # 风险等级: 0=安全, 1=注意, 2=警戒, 3=危险
