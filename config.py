
"""
磁偶极子定位系统配置文件
=======================

用户可以根据需要修改此文件中的配置参数。
"""

# ===================== 传感器配置 =====================
# 传感器固定位置（单位：米）
# 修改这里的值以匹配您的实际传感器位置
FIXED_SENSOR_POS = {
    50: (0.1, 0.0, 0.0),   # 传感器ID=50，位置(x=0.1, y=0, z=0)
    51: (0.0, 0.1, 0.0)    # 传感器ID=51，位置(x=0, y=0.1, z=0)
    # 可以添加更多传感器，例如:
    # 52: (0.0, 0.0, 0.1),
    # 53: (0.1, 0.1, 0.0),
}

# ===================== 求解参数默认值 =====================
# 梯度下降参数
DEFAULT_LEARNING_RATE_POS = 1000.0    # 位置学习率
DEFAULT_LEARNING_RATE_MOMENT = 10.0   # 磁矩学习率
DEFAULT_MAX_ITERATIONS = 10000        # 最大迭代次数
DEFAULT_TOLERANCE = 1e-6              # 收敛容忍度
DEFAULT_LEARNING_RATE_DECAY = 0.9995  # 学习率衰减
DEFAULT_MOMENTUM = 0.9                # 动量系数

# 初始参数默认值
DEFAULT_INIT_POSITION = [0.05, 0.05, 0.05]  # 初始位置 (m)
DEFAULT_INIT_MOMENT = [0.5, 0.5, 0.5]       # 初始磁矩 (A·m²)

# ===================== 可视化参数 =====================
# 3D可视化范围
VISUALIZATION_MARGIN = 0.05  # 可视化边界余量 (m)
MAGNETIC_FIELD_SCALE = 5000  # 磁场矢量缩放系数

# 颜色配置
SENSOR_COLORS = ['red', 'green', 'blue', 'orange', 'purple']
SENSOR_MARKERS = ['^', 's', 'o', 'v', 'd']
TRUE_DIPOLE_COLOR = 'green'
SOLVED_DIPOLE_COLOR = 'blue'

# ===================== 数据文件配置 =====================
# 支持的文件格式
SUPPORTED_FILE_FORMATS = [
    ("所有支持的文件", "*.txt;*.csv;*.xlsx;*.xls"),
    ("文本文件", "*.txt"),
    ("CSV文件", "*.csv"),
    ("Excel文件", "*.xlsx;*.xls")
]

# 表格列名映射（自动识别时使用）
COLUMN_MAPPING = {
    'time': ['time', 'timestamp', '时间', '测量时间', 'Time', 'Timestamp'],
    'sensor_id': ['sensor_id', 'id', 'device_id', '传感器ID', '设备ID', 'SensorID'],
    'Bx': ['Bx', 'bx', '磁场X', '磁场_X', '磁场X分量', 'B_x'],
    'By': ['By', 'by', '磁场Y', '磁场_Y', '磁场Y分量', 'B_y'],
    'Bz': ['Bz', 'bz', '磁场Z', '磁场_Z', '磁场Z分量', 'B_z']
}

# ===================== 模拟数据生成参数 =====================
# 模拟磁偶极子参数
SIM_DIPOLE_POSITION = [0.08, 0.08, 0.08]  # 位置 (m)
SIM_DIPOLE_MOMENT = [0.8, 0.8, 0.8]       # 磁矩 (A·m²)
SIM_NOISE_LEVEL = 1e-8                    # 噪声水平 (T)
SIM_NUM_SAMPLES = 10                      # 模拟数据点数

# ===================== 导出配置 =====================
EXPORT_DECIMAL_PLACES = 6  # 导出数据的小数位数

# ===================== 系统配置 =====================
GUI_TITLE = "磁偶极子定位与磁矩求解系统（增强版）"
GUI_SIZE = "1400x900"
PLOT_DPI = 100
# ===================== 求解参数默认值 =====================
# 梯度下降参数
DEFAULT_LEARNING_RATE_POS = 10.0      # 位置学习率（降低）
DEFAULT_LEARNING_RATE_MOMENT = 0.1    # 磁矩学习率（降低）
DEFAULT_MAX_ITERATIONS = 20000        # 最大迭代次数（增加）
DEFAULT_TOLERANCE = 1e-8              # 收敛容忍度（减小）
DEFAULT_LEARNING_RATE_DECAY = 0.999   # 学习率衰减（调整）
DEFAULT_MOMENTUM = 0.8                # 动量系数（调整）

# 初始参数默认值（更接近真实值）
DEFAULT_INIT_POSITION = [0.06, 0.06, 0.06]  # 初始位置 (m) - 接近真实值
DEFAULT_INIT_MOMENT = [0.6, 0.6, 0.6]       # 初始磁矩 (A·m²) - 接近真实值

# 多起始点优化参数
MULTISTART_N_STARTS = 5               # 多起始点数量
MULTISTART_N_ITER = 2000              # 每个起始点的迭代次数