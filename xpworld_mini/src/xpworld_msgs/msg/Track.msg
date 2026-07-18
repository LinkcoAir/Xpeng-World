# 单个追踪目标
int32 track_id                      # 唯一追踪ID
string class_name                   # 类别名称
float32 age                         # 追踪存在时间（秒）
int32 hits                          # 连续检测命中次数
float32 x                           # 当前x坐标（米，车辆坐标系）
float32 y                           # 当前y坐标（米，车辆坐标系）
float32 z                           # 当前z坐标（米，车辆坐标系）
float32 vx                          # x方向速度 m/s
float32 vy                          # y方向速度 m/s
float32 speed                       # 合速度 m/s
float32 heading                     # 运动方向（弧度）
float32[] history_x                 # 历史x坐标
float32[] history_y                 # 历史y坐标
float32[] history_t                 # 历史时间戳
