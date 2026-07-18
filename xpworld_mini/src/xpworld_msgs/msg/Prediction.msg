# 单个目标的轨迹预测
int32 track_id                  # 追踪ID
float32[] trajectory_x          # 未来30帧预测x坐标（米）
float32[] trajectory_y          # 未来30帧预测y坐标（米）
float32[] trajectory_z          # 未来30帧预测z坐标（米）
float32[] timestamps            # 对应的时间戳（秒，相对当前时间）
float32 prediction_confidence   # 预测置信度
string behavior_label           # 行为标签 e.g. "crossing", "standing", "walking_along"
