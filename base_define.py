
import numpy as np
import re
import pandas as pd
import os

# 物理常数：真空磁导率 (H/m)
MU0 = 4 * np.pi * 1e-7

# ===================== 固定双传感器位置 =====================
FIXED_SENSOR_POS = {
    50: (0.1, 0.0, 0.0),   # 传感器ID=50，位置(x=0.1, y=0, z=0)
    51: (0.0, 0.1, 0.0)    # 传感器ID=51，位置(x=0, y=0.1, z=0)
}

class MagneticDipole:
    """磁偶极子类：定义位置和磁矩"""
    def __init__(self, m_x=0.0, m_y=0.0, m_z=0.0, pos_x=0.0, pos_y=0.0, pos_z=0.0):
        self.m_x = m_x
        self.m_y = m_y
        self.m_z = m_z
        self.pos_x = pos_x
        self.pos_y = pos_y
        self.pos_z = pos_z
    
    def get_magnetic_moment(self):
        return (self.m_x, self.m_y, self.m_z)
    
    def get_position(self):
        return (self.pos_x, self.pos_y, self.pos_z)
    
    def set_position(self, x, y, z):
        self.pos_x = x
        self.pos_y = y
        self.pos_z = z
    
    def set_magnetic_moment(self, mx, my, mz):
        self.m_x = mx
        self.m_y = my
        self.m_z = mz
    
    def get_dipole_direction(self):
        moment = np.array([self.m_x, self.m_y, self.m_z])
        norm = np.linalg.norm(moment)
        if norm < 1e-10:
            return (0.0, 0.0, 0.0)
        return (self.m_x / norm, self.m_y / norm, self.m_z / norm)

class MagneticSensor:
    """磁场传感器类"""
    def __init__(self, sensor_id, pos_x=0.0, pos_y=0.0, pos_z=0.0):
        self.sensor_id = sensor_id
        self.pos_x = pos_x
        self.pos_y = pos_y
        self.pos_z = pos_z
        self.Bx = 0.0
        self.By = 0.0
        self.Bz = 0.0
        self.measure_time = ""
        self.time_stamp = None
        self.history_Bx = []
        self.history_By = []
        self.history_Bz = []
        self.history_time = []
    
    def get_position(self):
        return (self.pos_x, self.pos_y, self.pos_z)
    
    def clear_history(self):
        self.history_Bx = []
        self.history_By = []
        self.history_Bz = []
        self.history_time = []
    
    def set_measured_field(self, Bx, By, Bz, measure_time=""):
        self.Bx = Bx
        self.By = By
        self.Bz = Bz
        self.measure_time = measure_time
        
        if measure_time:
            self.history_Bx.append(Bx)
            self.history_By.append(By)
            self.history_Bz.append(Bz)
            self.history_time.append(measure_time)
            
            try:
                from datetime import datetime
                self.time_stamp = datetime.strptime(measure_time, "%Y-%m-%d %H:%M:%S.%f").timestamp()
            except:
                try:
                    self.time_stamp = datetime.strptime(measure_time, "%Y-%m-%d %H:%M:%S").timestamp()
                except:
                    self.time_stamp = None
    
    def get_measured_field(self):
        return (self.Bx, self.By, self.Bz)
    
    def calculate_field_from_dipole(self, dipole):
        """计算磁偶极子在传感器位置产生的磁场"""
        r_dipole = np.array([dipole.pos_x, dipole.pos_y, dipole.pos_z])
        m = np.array([dipole.m_x, dipole.m_y, dipole.m_z])
        r_sensor = np.array([self.pos_x, self.pos_y, self.pos_z])
        r = r_sensor - r_dipole
        r_mag = np.linalg.norm(r)
        
        # 防止距离过近导致数值问题
        if r_mag < 1e-6:
            return np.array([0.0, 0.0, 0.0])
        
        r_unit = r / r_mag
        m_dot_r = np.dot(m, r_unit)
        
        # 磁偶极子磁场公式：B = (μ₀/4π) * [3(m·r̂)r̂ - m] / r³
        B = (MU0 / (4 * np.pi)) * (3 * m_dot_r * r_unit - m) / (r_mag ** 3)
        
        return B
    
    def measure_field(self, dipole):
        """计算并设置磁场"""
        B = self.calculate_field_from_dipole(dipole)
        if B is not None:
            self.Bx = B[0]
            self.By = B[1]
            self.Bz = B[2]
            return True
        return False

def calculate_field_at_point(dipole, point):
    """计算磁偶极子在给定点的磁场"""
    r_dipole = np.array([dipole.pos_x, dipole.pos_y, dipole.pos_z])
    m = np.array([dipole.m_x, dipole.m_y, dipole.m_z])
    r = point - r_dipole
    r_mag = np.linalg.norm(r)
    
    if r_mag < 1e-6:
        return np.array([0.0, 0.0, 0.0])
    
    r_unit = r / r_mag
    m_dot_r = np.dot(m, r_unit)
    
    B = (MU0 / (4 * np.pi)) * (3 * m_dot_r * r_unit - m) / (r_mag ** 3)
    return B

def calculate_loss(dipole, sensors):
    """计算损失函数（均方误差）"""
    total_loss = 0.0
    n_sensors = len(sensors)
    
    for sensor in sensors:
        # 计算预测磁场
        B_pred = calculate_field_at_point(dipole, np.array([sensor.pos_x, sensor.pos_y, sensor.pos_z]))
        B_meas = np.array([sensor.Bx, sensor.By, sensor.Bz])
        
        # 计算误差（转换为uT进行归一化）
        error = B_pred - B_meas
        loss_per_sensor = np.sum(error ** 2) * 1e12  # 转换为uT²
        
        total_loss += loss_per_sensor
    
    return total_loss / n_sensors

def calculate_gradient(dipole, sensors, h=1e-6):
    """计算损失函数的梯度（数值差分法）"""
    # 初始化梯度
    grad_pos = np.zeros(3)
    grad_moment = np.zeros(3)
    
    # 计算当前位置的损失
    current_loss = calculate_loss(dipole, sensors)
    
    # 位置梯度
    for i in range(3):
        # 创建临时偶极子并扰动位置
        temp_dipole = MagneticDipole(
            m_x=dipole.m_x, m_y=dipole.m_y, m_z=dipole.m_z,
            pos_x=dipole.pos_x, pos_y=dipole.pos_y, pos_z=dipole.pos_z
        )
        
        if i == 0:
            temp_dipole.pos_x += h
        elif i == 1:
            temp_dipole.pos_y += h
        else:
            temp_dipole.pos_z += h
        
        loss_plus = calculate_loss(temp_dipole, sensors)
        grad_pos[i] = (loss_plus - current_loss) / h
    
    # 磁矩梯度
    for i in range(3):
        # 创建临时偶极子并扰动磁矩
        temp_dipole = MagneticDipole(
            m_x=dipole.m_x, m_y=dipole.m_y, m_z=dipole.m_z,
            pos_x=dipole.pos_x, pos_y=dipole.pos_y, pos_z=dipole.pos_z
        )
        
        if i == 0:
            temp_dipole.m_x += h
        elif i == 1:
            temp_dipole.m_y += h
        else:
            temp_dipole.m_z += h
        
        loss_plus = calculate_loss(temp_dipole, sensors)
        grad_moment[i] = (loss_plus - current_loss) / h
    
    return grad_pos, grad_moment

def gradient_descent_solve(sensors, init_pos, init_moment, 
                           lr_pos=0.01, lr_moment=0.001,
                           max_iter=5000, tol=1e-8):
    """改进的梯度下降求解"""
    # 初始化偶极子
    dipole = MagneticDipole(
        m_x=init_moment[0], m_y=init_moment[1], m_z=init_moment[2],
        pos_x=init_pos[0], pos_y=init_pos[1], pos_z=init_pos[2]
    )
    
    error_history = []
    prev_loss = calculate_loss(dipole, sensors)
    error_history.append(prev_loss)
    
    print(f"初始损失: {prev_loss:.6f} uT²")
    print(f"初始位置: ({init_pos[0]:.3f}, {init_pos[1]:.3f}, {init_pos[2]:.3f}) m")
    print(f"初始磁矩: ({init_moment[0]:.3f}, {init_moment[1]:.3f}, {init_moment[2]:.3f}) A·m²")
    
    # 自适应学习率参数
    lr_pos_current = lr_pos
    lr_moment_current = lr_moment
    patience = 0
    patience_limit = 100
    
    for i in range(max_iter):
        # 计算梯度
        grad_pos, grad_moment = calculate_gradient(dipole, sensors)
        
        # 梯度裁剪（防止梯度爆炸）
        grad_pos_norm = np.linalg.norm(grad_pos)
        if grad_pos_norm > 1e3:
            grad_pos = grad_pos / grad_pos_norm * 1e3
        
        grad_moment_norm = np.linalg.norm(grad_moment)
        if grad_moment_norm > 1e3:
            grad_moment = grad_moment / grad_moment_norm * 1e3
        
        # 更新参数
        dipole.pos_x -= lr_pos_current * grad_pos[0]
        dipole.pos_y -= lr_pos_current * grad_pos[1]
        dipole.pos_z -= lr_pos_current * grad_pos[2]
        
        dipole.m_x -= lr_moment_current * grad_moment[0]
        dipole.m_y -= lr_moment_current * grad_moment[1]
        dipole.m_z -= lr_moment_current * grad_moment[2]
        
        # 计算新损失
        curr_loss = calculate_loss(dipole, sensors)
        error_history.append(curr_loss)
        
        # 自适应学习率调整
        if i > 0:
            loss_change = abs(curr_loss - prev_loss)
            if loss_change < tol:
                patience += 1
                if patience >= patience_limit:
                    print(f"收敛: 损失变化小于容忍度持续{patience_limit}次迭代")
                    break
            else:
                patience = 0
            
            # 如果损失增加，减小学习率
            if curr_loss > prev_loss * 1.01:  # 损失增加了1%
                lr_pos_current *= 0.5
                lr_moment_current *= 0.5
                # 回溯：撤销更新
                dipole.pos_x += lr_pos_current * grad_pos[0]
                dipole.pos_y += lr_pos_current * grad_pos[1]
                dipole.pos_z += lr_pos_current * grad_pos[2]
                
                dipole.m_x += lr_moment_current * grad_moment[0]
                dipole.m_y += lr_moment_current * grad_moment[1]
                dipole.m_z += lr_moment_current * grad_moment[2]
                continue
        
        # 每100次迭代打印一次进度
        if i % 100 == 0:
            grad_pos_mag = np.linalg.norm(grad_pos)
            grad_moment_mag = np.linalg.norm(grad_moment)
            
            print(f"迭代 {i}: 损失={curr_loss:.6f} uT²")
            print(f"      位置梯度范数={grad_pos_mag:.6f}, 磁矩梯度范数={grad_moment_mag:.6f}")
            print(f"      位置=({dipole.pos_x:.6f}, {dipole.pos_y:.6f}, {dipole.pos_z:.6f})")
            print(f"      磁矩=({dipole.m_x:.6f}, {dipole.m_y:.6f}, {dipole.m_z:.6f})")
            print(f"      学习率: 位置={lr_pos_current:.6f}, 磁矩={lr_moment_current:.6f}")
        
        prev_loss = curr_loss
        
        # 检查收敛
        if curr_loss < 1e-3:
            print(f"收敛: 损失已降至{curr_loss:.6f} uT²以下")
            break
    
    print(f"迭代结束，共{i+1}次迭代")
    print(f"最终损失: {error_history[-1]:.6f} uT²")
    print(f"最终位置: ({dipole.pos_x:.6f}, {dipole.pos_y:.6f}, {dipole.pos_z:.6f})")
    print(f"最终磁矩: ({dipole.m_x:.6f}, {dipole.m_y:.6f}, {dipole.m_z:.6f})")
    
    return dipole, error_history

def solve_dipole_analytic(sensors):
    """使用解析方法初步估计磁偶极子参数"""
    if len(sensors) < 2:
        print("需要至少两个传感器才能使用解析方法")
        return None
    
    # 获取两个传感器的位置和测量值
    sensor1 = sensors[0]
    sensor2 = sensors[1]
    
    r1 = np.array([sensor1.pos_x, sensor1.pos_y, sensor1.pos_z])
    r2 = np.array([sensor2.pos_x, sensor2.pos_y, sensor2.pos_z])
    B1 = np.array([sensor1.Bx, sensor1.By, sensor1.Bz])
    B2 = np.array([sensor2.Bx, sensor2.By, sensor2.Bz])
    
    # 计算传感器之间的距离
    sensor_distance = np.linalg.norm(r2 - r1)
    
    # 简化的估计：假设磁偶极子在两个传感器中间附近
    estimated_pos = (r1 + r2) / 2 * 0.8  # 稍微向内移动
    
    # 根据磁场大小估计磁矩
    B1_mag = np.linalg.norm(B1)
    B2_mag = np.linalg.norm(B2)
    avg_B_mag = (B1_mag + B2_mag) / 2
    
    # 磁偶极子磁场公式：|B| ≈ (μ₀/4π) * |m| / r³
    # 所以 |m| ≈ |B| * (4π/μ₀) * r³
    r_to_sensor1 = np.linalg.norm(r1 - estimated_pos)
    r_to_sensor2 = np.linalg.norm(r2 - estimated_pos)
    avg_r = (r_to_sensor1 + r_to_sensor2) / 2
    
    estimated_moment_mag = avg_B_mag * (4 * np.pi / MU0) * (avg_r ** 3)
    
    # 磁矩方向估计（取两个传感器磁场的平均值方向）
    B_avg = (B1 + B2) / 2
    B_avg_dir = B_avg / np.linalg.norm(B_avg) if np.linalg.norm(B_avg) > 1e-6 else np.array([1, 0, 0])
    
    estimated_moment = B_avg_dir * estimated_moment_mag
    
    dipole = MagneticDipole(
        m_x=estimated_moment[0], m_y=estimated_moment[1], m_z=estimated_moment[2],
        pos_x=estimated_pos[0], pos_y=estimated_pos[1], pos_z=estimated_pos[2]
    )
    
    print(f"解析法估计位置: ({estimated_pos[0]:.6f}, {estimated_pos[1]:.6f}, {estimated_pos[2]:.6f})")
    print(f"解析法估计磁矩: ({estimated_moment[0]:.6f}, {estimated_moment[1]:.6f}, {estimated_moment[2]:.6f})")
    
    return dipole

# ============ 添加到 base_define.py 末尾 ============

def load_sensor_data_from_file(file_path, sensors):
    """从文件加载传感器数据（支持多种格式）"""
    time_series_data = []
    
    try:
        if file_path.endswith('.txt'):
            # 文本文件格式
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    # 解析格式：时间 设备名称(id=XX) Bx_uT By_uT Bz_uT
                    parts = line.split()
                    if len(parts) >= 5:
                        time_str = parts[0]
                        device_str = parts[1]
                        
                        # 提取传感器ID
                        match = re.search(r'id=(\d+)', device_str)
                        if match:
                            sensor_id = int(match.group(1))
                            
                            # 查找对应的传感器对象
                            sensor = None
                            for s in sensors:
                                if s.sensor_id == sensor_id:
                                    sensor = s
                                    break
                            
                            if sensor:
                                Bx = float(parts[2]) * 1e-6  # uT转换为T
                                By = float(parts[3]) * 1e-6
                                Bz = float(parts[4]) * 1e-6
                                
                                sensor.set_measured_field(Bx, By, Bz, time_str)
                                time_series_data.append({
                                    "time": time_str,
                                    "sensor_id": sensor_id,
                                    "Bx": Bx,
                                    "By": By,
                                    "Bz": Bz
                                })
        
        elif file_path.endswith('.csv'):
            # CSV格式
            df = pd.read_csv(file_path)
            
            # 尝试自动识别列名
            column_mapping = {
                'time': ['time', 'timestamp', '时间', '测量时间', 'Time', 'Timestamp'],
                'sensor_id': ['sensor_id', 'id', 'device_id', '传感器ID', '设备ID', 'SensorID'],
                'Bx': ['Bx', 'bx', '磁场X', '磁场_X', '磁场X分量', 'B_x'],
                'By': ['By', 'by', '磁场Y', '磁场_Y', '磁场Y分量', 'B_y'],
                'Bz': ['Bz', 'bz', '磁场Z', '磁场_Z', '磁场Z分量', 'B_z']
            }
            
            # 查找实际列名
            actual_columns = {}
            for key, possible_names in column_mapping.items():
                for name in possible_names:
                    if name in df.columns:
                        actual_columns[key] = name
                        break
            
            if len(actual_columns) >= 5:  # 所有必需列都找到
                for _, row in df.iterrows():
                    sensor_id = int(row[actual_columns['sensor_id']])
                    
                    # 查找对应的传感器对象
                    sensor = None
                    for s in sensors:
                        if s.sensor_id == sensor_id:
                            sensor = s
                            break
                    
                    if sensor:
                        Bx = float(row[actual_columns['Bx']]) * 1e-6
                        By = float(row[actual_columns['By']]) * 1e-6
                        Bz = float(row[actual_columns['Bz']]) * 1e-6
                        time_str = str(row[actual_columns['time']])
                        
                        sensor.set_measured_field(Bx, By, Bz, time_str)
                        time_series_data.append({
                            "time": time_str,
                            "sensor_id": sensor_id,
                            "Bx": Bx,
                            "By": By,
                            "Bz": Bz
                        })
        
        elif file_path.endswith(('.xlsx', '.xls')):
            # Excel格式
            df = pd.read_excel(file_path)
            
            # 使用与CSV相同的列名识别逻辑
            column_mapping = {
                'time': ['time', 'timestamp', '时间', '测量时间', 'Time', 'Timestamp'],
                'sensor_id': ['sensor_id', 'id', 'device_id', '传感器ID', '设备ID', 'SensorID'],
                'Bx': ['Bx', 'bx', '磁场X', '磁场_X', '磁场X分量', 'B_x'],
                'By': ['By', 'by', '磁场Y', '磁场_Y', '磁场Y分量', 'B_y'],
                'Bz': ['Bz', 'bz', '磁场Z', '磁场_Z', '磁场Z分量', 'B_z']
            }
            
            actual_columns = {}
            for key, possible_names in column_mapping.items():
                for name in possible_names:
                    if name in df.columns:
                        actual_columns[key] = name
                        break
            
            if len(actual_columns) >= 5:
                for _, row in df.iterrows():
                    sensor_id = int(row[actual_columns['sensor_id']])
                    
                    sensor = None
                    for s in sensors:
                        if s.sensor_id == sensor_id:
                            sensor = s
                            break
                    
                    if sensor:
                        Bx = float(row[actual_columns['Bx']]) * 1e-6
                        By = float(row[actual_columns['By']]) * 1e-6
                        Bz = float(row[actual_columns['Bz']]) * 1e-6
                        time_str = str(row[actual_columns['time']])
                        
                        sensor.set_measured_field(Bx, By, Bz, time_str)
                        time_series_data.append({
                            "time": time_str,
                            "sensor_id": sensor_id,
                            "Bx": Bx,
                            "By": By,
                            "Bz": Bz
                        })
        
        print(f"成功加载 {len(time_series_data)} 条数据")
        return True, time_series_data
        
    except Exception as e:
        print(f"加载数据失败: {e}")
        return False, []

def solve_dipole_multistart(sensors, init_pos, init_moment, n_starts=5, n_iter=1000):
    """多起始点优化，避免局部最小值"""
    best_dipole = None
    best_loss = float('inf')
    best_history = []
    
    for start_idx in range(n_starts):
        print(f"\n起始点 {start_idx+1}/{n_starts}")
        
        # 在初始值附近添加随机扰动
        if start_idx == 0:
            # 第一个使用原始初始值
            perturbed_pos = init_pos.copy()
            perturbed_moment = init_moment.copy()
        else:
            # 其他使用随机扰动
            perturbed_pos = [
                init_pos[0] + np.random.uniform(-0.02, 0.02),
                init_pos[1] + np.random.uniform(-0.02, 0.02),
                init_pos[2] + np.random.uniform(-0.02, 0.02)
            ]
            perturbed_moment = [
                init_moment[0] * np.random.uniform(0.5, 1.5),
                init_moment[1] * np.random.uniform(0.5, 1.5),
                init_moment[2] * np.random.uniform(0.5, 1.5)
            ]
        
        # 运行梯度下降
        dipole, history = gradient_descent_solve(
            sensors=sensors,
            init_pos=perturbed_pos,
            init_moment=perturbed_moment,
            lr_pos=0.01,
            lr_moment=0.001,
            max_iter=n_iter
        )
        
        if dipole and history[-1] < best_loss:
            best_loss = history[-1]
            best_dipole = dipole
            best_history = history
    
    if best_dipole:
        print(f"\n最佳损失: {best_loss:.6f} uT²")
        return best_dipole, best_history
    else:
        return None, []
