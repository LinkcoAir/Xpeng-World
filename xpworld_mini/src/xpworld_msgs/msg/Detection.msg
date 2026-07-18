# 单个目标检测结果
string class_name       # 类别名称 e.g. "person", "car", "bicycle"
float32 confidence      # 检测置信度 0.0-1.0
float32 x_center        # 归一化中心x坐标 0.0-1.0
float32 y_center        # 归一化中心y坐标 0.0-1.0
float32 width           # 归一化宽度 0.0-1.0
float32 height          # 归一化高度 0.0-1.0
float32 distance        # 目标距离（米）
float32 azimuth         # 水平方位角（度）
int32 object_id         # 追踪ID
