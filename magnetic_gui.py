import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d import Axes3D
from base_define import MagneticDipole, MagneticSensor, load_sensor_data_from_file, gradient_descent_solve, FIXED_SENSOR_POS
import os
import pandas as pd
from base_define import solve_dipole_multistart,calculate_loss,solve_dipole_analytic
class MagneticSimulationGUI:
    """磁偶极子定位系统的GUI界面"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("磁偶极子定位与磁矩求解系统（增强版）")
        self.root.geometry("1400x900")
        
        # 初始化核心数据
        self.sensors = self._init_sensors()  # 固定双传感器
        self.opt_dipole = None
        self.error_history = []
        self.test_dipole = None
        self.time_series_data = []
        self.current_file_path = ""
        
        # 创建GUI组件
        self._create_widgets()
        
        # 初始3D图更新
        self._update_3d_plot()
    
    def _init_sensors(self):
        """初始化固定位置的双传感器"""
        sensors = []
        for sensor_id, (x, y, z) in FIXED_SENSOR_POS.items():
            sensor = MagneticSensor(sensor_id=sensor_id, pos_x=x, pos_y=y, pos_z=z)
            sensors.append(sensor)
            print(f"初始化传感器{sensor_id}，位置：({x}, {y}, {z}) m")
        return sensors
    
    def _create_widgets(self):
        """创建GUI组件"""
        # 1. 顶部控制面板
        frame_control = ttk.LabelFrame(self.root, text="控制面板")
        frame_control.pack(fill="x", padx=10, pady=5)
        
        # 加载数据按钮组
        btn_frame = ttk.Frame(frame_control)
        btn_frame.pack(side="left", padx=10, pady=5)
        
        btn_load = ttk.Button(btn_frame, text="加载传感器数据", command=self._load_sensor_data)
        btn_load.pack(side="left", padx=5, pady=5)
        
        btn_gen_sim = ttk.Button(btn_frame, text="生成模拟测试数据", command=self._generate_sim_data)
        btn_gen_sim.pack(side="left", padx=5, pady=5)
        
        btn_export = ttk.Button(btn_frame, text="导出结果", command=self._export_results)
        btn_export.pack(side="left", padx=5, pady=5)
        
        # 文件信息显示
        self.file_label = ttk.Label(frame_control, text="未加载数据文件")
        self.file_label.pack(side="right", padx=10, pady=5)
        
        # 2. 中间参数设置区
        frame_params = ttk.LabelFrame(self.root, text="求解参数设置")
        frame_params.pack(fill="x", padx=10, pady=5)
        
        # 左侧：初始参数
        param_left = ttk.Frame(frame_params)
        param_left.grid(row=0, column=0, padx=20, pady=10, sticky="w")
        
        ttk.Label(param_left, text="初始位置 (m)：").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.var_pos_x = tk.StringVar(value="0.05")
        self.var_pos_y = tk.StringVar(value="0.05")
        self.var_pos_z = tk.StringVar(value="0.05")
        ttk.Entry(param_left, textvariable=self.var_pos_x, width=10).grid(row=0, column=1, padx=5, pady=5)
        ttk.Entry(param_left, textvariable=self.var_pos_y, width=10).grid(row=0, column=2, padx=5, pady=5)
        ttk.Entry(param_left, textvariable=self.var_pos_z, width=10).grid(row=0, column=3, padx=5, pady=5)
        
        ttk.Label(param_left, text="初始磁矩 (A·m²)：").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        self.var_mx = tk.StringVar(value="0.5")
        self.var_my = tk.StringVar(value="0.5")
        self.var_mz = tk.StringVar(value="0.5")
        ttk.Entry(param_left, textvariable=self.var_mx, width=10).grid(row=1, column=1, padx=5, pady=5)
        ttk.Entry(param_left, textvariable=self.var_my, width=10).grid(row=1, column=2, padx=5, pady=5)
        ttk.Entry(param_left, textvariable=self.var_mz, width=10).grid(row=1, column=3, padx=5, pady=5)
        
        # 右侧：求解参数
        param_right = ttk.Frame(frame_params)
        param_right.grid(row=0, column=1, padx=20, pady=10, sticky="w")
        
        ttk.Label(param_right, text="位置学习率：").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.var_lr_pos = tk.StringVar(value="1000.0")
        ttk.Entry(param_right, textvariable=self.var_lr_pos, width=10).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(param_right, text="磁矩学习率：").grid(row=1, column=0, padx=5, pady=5, sticky="w")
        self.var_lr_moment = tk.StringVar(value="10.0")
        ttk.Entry(param_right, textvariable=self.var_lr_moment, width=10).grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(param_right, text="最大迭代次数：").grid(row=0, column=2, padx=5, pady=5, sticky="w")
        self.var_max_iter = tk.StringVar(value="10000")
        ttk.Entry(param_right, textvariable=self.var_max_iter, width=10).grid(row=0, column=3, padx=5, pady=5)
        
        # 求解按钮
        btn_solve = ttk.Button(frame_params, text="开始梯度下降求解", command=self._solve_dipole)
        btn_solve.grid(row=0, column=2, padx=30, pady=5, sticky="n")
        
        # 3. 底部结果展示区（使用Notebook标签页）
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=5)
        
        # 标签页1：结果与可视化
        tab1 = ttk.Frame(notebook)
        notebook.add(tab1, text="结果可视化")
        
        # 3.1 左侧结果文本区
        frame_text = ttk.LabelFrame(tab1, text="求解结果与时间戳")
        frame_text.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        
        self.text_result = tk.Text(frame_text, height=25, width=50)
        scroll_text = ttk.Scrollbar(frame_text, orient="vertical", command=self.text_result.yview)
        self.text_result.configure(yscrollcommand=scroll_text.set)
        self.text_result.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scroll_text.pack(side="right", fill="y")
        
        # 3.2 右侧图表区
        frame_charts = ttk.Frame(tab1)
        frame_charts.pack(side="right", fill="both", expand=True, padx=5, pady=5)
        
        # 上部：损失曲线
        frame_loss = ttk.LabelFrame(frame_charts, text="梯度下降损失曲线")
        frame_loss.pack(side="top", fill="both", expand=True, padx=5, pady=5)
        
        self.fig_loss = Figure(figsize=(8, 4), dpi=100)
        self.ax_loss = self.fig_loss.add_subplot(111)
        self.ax_loss.set_xlabel("迭代次数")
        self.ax_loss.set_ylabel("损失 (uT²)")
        self.ax_loss.set_title("梯度下降损失变化")
        self.ax_loss.grid(True, alpha=0.3)
        self.canvas_loss = FigureCanvasTkAgg(self.fig_loss, master=frame_loss)
        self.canvas_loss.draw()
        self.canvas_loss.get_tk_widget().pack(fill="both", expand=True)
        
        # 下部：3D可视化
        frame_3d = ttk.LabelFrame(frame_charts, text="3D空间可视化")
        frame_3d.pack(side="bottom", fill="both", expand=True, padx=5, pady=5)
        
        self.fig_3d = Figure(figsize=(8, 5), dpi=100)
        self.ax_3d = self.fig_3d.add_subplot(111, projection='3d')
        self.ax_3d.set_xlabel("X (m)")
        self.ax_3d.set_ylabel("Y (m)")
        self.ax_3d.set_zlabel("Z (m)")
        self.ax_3d.set_title("传感器与磁偶极子空间分布")
        self.canvas_3d = FigureCanvasTkAgg(self.fig_3d, master=frame_3d)
        self.canvas_3d.draw()
        self.canvas_3d.get_tk_widget().pack(fill="both", expand=True)
        
        # 标签页2：时序数据可视化
        tab2 = ttk.Frame(notebook)
        notebook.add(tab2, text="时序数据分析")
        self._create_time_series_tab(tab2)
        
        # 标签页3：批量处理
        tab3 = ttk.Frame(notebook)
        notebook.add(tab3, text="批量处理")
        self._create_batch_processing_tab(tab3)
    
    def _create_time_series_tab(self, parent):
        """创建时序数据标签页"""
        # 控制面板
        frame_control = ttk.Frame(parent)
        frame_control.pack(fill="x", padx=10, pady=5)
        
        ttk.Label(frame_control, text="选择传感器：").pack(side="left", padx=5)
        self.sensor_var = tk.StringVar(value="50")
        sensor_combo = ttk.Combobox(frame_control, textvariable=self.sensor_var, values=["50", "51"], width=10)
        sensor_combo.pack(side="left", padx=5)
        
        ttk.Label(frame_control, text="磁场分量：").pack(side="left", padx=5)
        self.field_var = tk.StringVar(value="Bx")
        field_combo = ttk.Combobox(frame_control, textvariable=self.field_var, values=["Bx", "By", "Bz"], width=10)
        field_combo.pack(side="left", padx=5)
        
        btn_plot = ttk.Button(frame_control, text="绘制时序图", command=self._plot_time_series)
        btn_plot.pack(side="left", padx=10)
        
        # 图表区域
        self.fig_time = Figure(figsize=(10, 6), dpi=100)
        self.ax_time = self.fig_time.add_subplot(111)
        self.ax_time.set_xlabel("时间")
        self.ax_time.set_ylabel("磁场强度 (uT)")
        self.ax_time.set_title("传感器磁场时序变化")
        self.ax_time.grid(True, alpha=0.3)
        
        self.canvas_time = FigureCanvasTkAgg(self.fig_time, master=parent)
        self.canvas_time.draw()
        self.canvas_time.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
    
    def _create_batch_processing_tab(self, parent):
        """创建批量处理标签页"""
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        ttk.Label(frame, text="批量处理功能", font=("Arial", 14)).pack(pady=10)
        
        # 批量加载文件夹
        btn_batch_load = ttk.Button(frame, text="批量加载数据文件夹", command=self._batch_load_data)
        btn_batch_load.pack(pady=10)
        
        # 参数扫描
        frame_scan = ttk.LabelFrame(frame, text="参数扫描")
        frame_scan.pack(fill="x", pady=10)
        
        ttk.Label(frame_scan, text="初始位置扫描范围：").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        ttk.Label(frame_scan, text="X: ").grid(row=1, column=0, padx=5, sticky="w")
        self.scan_x_min = ttk.Entry(frame_scan, width=8)
        self.scan_x_min.grid(row=1, column=1, padx=2)
        self.scan_x_min.insert(0, "0.01")
        ttk.Label(frame_scan, text="~").grid(row=1, column=2)
        self.scan_x_max = ttk.Entry(frame_scan, width=8)
        self.scan_x_max.grid(row=1, column=3, padx=2)
        self.scan_x_max.insert(0, "0.1")
        
        ttk.Label(frame_scan, text="步长：").grid(row=1, column=4, padx=5, sticky="w")
        self.scan_x_step = ttk.Entry(frame_scan, width=8)
        self.scan_x_step.grid(row=1, column=5, padx=2)
        self.scan_x_step.insert(0, "0.02")
        
        btn_scan = ttk.Button(frame_scan, text="执行参数扫描", command=self._run_parameter_scan)
        btn_scan.grid(row=2, column=0, columnspan=6, pady=10)
        
        # 结果显示区域
        self.text_batch = tk.Text(frame, height=15, width=80)
        scroll_batch = ttk.Scrollbar(frame, orient="vertical", command=self.text_batch.yview)
        self.text_batch.configure(yscrollcommand=scroll_batch.set)
        self.text_batch.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scroll_batch.pack(side="right", fill="y")
    
    def _load_sensor_data(self):
        """加载传感器数据（支持多种格式）"""
        file_path = filedialog.askopenfilename(
            title="选择传感器数据文件",
            filetypes=[
                ("所有支持的文件", "*.txt;*.csv;*.xlsx;*.xls"),
                ("文本文件", "*.txt"),
                ("CSV文件", "*.csv"),
                ("Excel文件", "*.xlsx;*.xls")
            ]
        )
        
        if not file_path:
            return
        
        self.current_file_path = file_path
        self.file_label.config(text=f"文件: {os.path.basename(file_path)}")
        
        # 调用加载函数
        success, self.time_series_data = load_sensor_data_from_file(file_path, self.sensors)
        
        if success:
            # 清空结果文本框
            self.text_result.delete(1.0, tk.END)
            
            # 显示加载信息
            self.text_result.insert(tk.END, f"===== 加载数据文件：{file_path} =====\n")
            self.text_result.insert(tk.END, f"数据条数：{len(self.time_series_data)}\n")
            self.text_result.insert(tk.END, f"时间范围：{self.time_series_data[0]['time']} ~ {self.time_series_data[-1]['time']}\n\n")
            
            # 展示每个传感器的最新测量值
            for sensor in self.sensors:
                Bx, By, Bz = sensor.get_measured_field()
                if len(sensor.history_time) > 0:
                    self.text_result.insert(tk.END, f"传感器{sensor.sensor_id}：\n")
                    self.text_result.insert(tk.END, f"  测量时间：{sensor.measure_time}\n")
                    self.text_result.insert(tk.END, f"  磁场强度：Bx={Bx*1e6:.2f}uT, By={By*1e6:.2f}uT, Bz={Bz*1e6:.2f}uT\n")
                    self.text_result.insert(tk.END, f"  数据点数：{len(sensor.history_time)}\n\n")
            
            self.text_result.insert(tk.END, "====================\n")
            
            # 更新可视化
            self._update_3d_plot()
            self._plot_time_series()  # 自动绘制时序图
            
            messagebox.showinfo("成功", f"成功加载{len(self.time_series_data)}条时序数据！")
        else:
            messagebox.showerror("失败", "数据加载失败！")
        
        self.text_result.see(tk.END)
    
    def _plot_time_series(self):
        """绘制时序磁场变化图"""
        if len(self.time_series_data) == 0:
            return
        
        try:
            sensor_id = int(self.sensor_var.get())
            field = self.field_var.get()
            
            # 查找对应传感器的数据
            sensor_data = [d for d in self.time_series_data if d['sensor_id'] == sensor_id]
            
            if len(sensor_data) == 0:
                messagebox.showwarning("警告", f"传感器{sensor_id}没有数据！")
                return
            
            # 提取时间和磁场数据
            times = [d['time'] for d in sensor_data]
            
            if field == 'Bx':
                values = [d['Bx'] * 1e6 for d in sensor_data]  # 转换为uT
            elif field == 'By':
                values = [d['By'] * 1e6 for d in sensor_data]
            else:
                values = [d['Bz'] * 1e6 for d in sensor_data]
            
            # 绘制图表
            self.ax_time.clear()
            
            # 简化时间显示（如果数据点太多）
            if len(times) > 50:
                # 每隔n个点显示一个标签
                n = len(times) // 10
                plot_times = list(range(len(times)))
                self.ax_time.plot(plot_times, values, 'b-', linewidth=1.5)
                self.ax_time.set_xlabel("数据点索引")
                self.ax_time.set_xticks(range(0, len(times), n))
                self.ax_time.set_xticklabels([times[i] for i in range(0, len(times), n)], rotation=45)
            else:
                plot_times = times
                self.ax_time.plot(plot_times, values, 'b-o', linewidth=1.5, markersize=4)
                self.ax_time.set_xlabel("时间")
                plt.setp(self.ax_time.get_xticklabels(), rotation=45, ha='right')
            
            self.ax_time.set_ylabel(f"{field} 磁场强度 (uT)")
            self.ax_time.set_title(f"传感器{sensor_id} {field}分量时序变化")
            self.ax_time.grid(True, alpha=0.3)
            
            # 添加统计信息
            mean_val = np.mean(values)
            std_val = np.std(values)
            self.ax_time.axhline(y=mean_val, color='r', linestyle='--', alpha=0.5, label=f'均值: {mean_val:.2f}uT')
            self.ax_time.legend()
            
            self.fig_time.tight_layout()
            self.canvas_time.draw()
            
        except Exception as e:
            print(f"绘制时序图失败: {e}")
    
    def _generate_sim_data(self):
        """生成双传感器的模拟测试数据（带时间戳）"""
        from datetime import datetime, timedelta
        current_time = datetime.now()
        
        # 清空传感器历史数据
        for sensor in self.sensors:
            sensor.clear_history()
        
        # 生成真实磁偶极子
        self.test_dipole = MagneticDipole(
            m_x=0.8, m_y=0.8, m_z=0.8,
            pos_x=0.08, pos_y=0.08, pos_z=0.08
        )
        
        # 模拟生成多组数据
        num_samples = 10
        time_series_data = []
        
        self.text_result.delete(1.0, tk.END)
        self.text_result.insert(tk.END, "\n===== 生成模拟数据 =====\n")
        self.text_result.insert(tk.END, f"真实磁偶极子位置：x={self.test_dipole.pos_x:.6f}, y={self.test_dipole.pos_y:.6f}, z={self.test_dipole.pos_z:.6f}\n")
        self.text_result.insert(tk.END, f"真实磁偶极子磁矩：mx={self.test_dipole.m_x:.6f}, my={self.test_dipole.m_y:.6f}, mz={self.test_dipole.m_z:.6f}\n")
        self.text_result.insert(tk.END, f"生成{num_samples}组数据\n\n")
        
        for i in range(num_samples):
            measure_time = (current_time + timedelta(seconds=i*0.1)).strftime("%Y-%m-d %H:%M:%S.%f")[:-3]
            
            # 添加微小扰动
            if i > 0:
                self.test_dipole.pos_x += np.random.uniform(-0.001, 0.001)
                self.test_dipole.pos_y += np.random.uniform(-0.001, 0.001)
            
            for sensor in self.sensors:
                success = sensor.measure_field(self.test_dipole)
                if success:
                    # 添加测量噪声
                    noise = np.random.normal(0, 1e-8, 3)  # 1e-8 T 噪声
                    Bx = sensor.Bx + noise[0]
                    By = sensor.By + noise[1]
                    Bz = sensor.Bz + noise[2]
                    
                    sensor.set_measured_field(Bx, By, Bz, measure_time)
                    
                    time_series_data.append({
                        "time": measure_time,
                        "sensor_id": sensor.sensor_id,
                        "Bx": Bx, "By": By, "Bz": Bz
                    })
        
        self.time_series_data = time_series_data
        
        # 显示最后一条数据
        for sensor in self.sensors:
            Bx, By, Bz = sensor.get_measured_field()
            self.text_result.insert(tk.END, f"传感器{sensor.sensor_id} 最后测量：Bx={Bx*1e6:.2f}uT, By={By*1e6:.2f}uT, Bz={Bz*1e6:.2f}uT\n")
        
        self.text_result.insert(tk.END, "====================\n")
        self.text_result.see(tk.END)
        
        self._update_3d_plot()
        self._plot_time_series()
        messagebox.showinfo("成功", f"生成{num_samples}组双传感器模拟数据！")
    
    def _solve_dipole(self):
        """执行梯度下降求解（改进版）"""
        try:
            init_pos = [float(self.var_pos_x.get()), float(self.var_pos_y.get()), float(self.var_pos_z.get())]
            init_moment = [float(self.var_mx.get()), float(self.var_my.get()), float(self.var_mz.get())]
            lr_pos = float(self.var_lr_pos.get())
            lr_moment = float(self.var_lr_moment.get())
            max_iter = int(self.var_max_iter.get())
            
            # 检查数据
            if all(s.get_measured_field() == (0.0, 0.0, 0.0) for s in self.sensors):
                messagebox.showwarning("警告", "未加载数据！将生成模拟数据测试。")
                self._generate_sim_data()
            
            # 执行求解
            self.text_result.insert(tk.END, f"\n开始梯度下降求解...\n")
            self.text_result.insert(tk.END, f"初始位置: ({init_pos[0]:.3f}, {init_pos[1]:.3f}, {init_pos[2]:.3f}) m\n")
            self.text_result.insert(tk.END, f"初始磁矩: ({init_moment[0]:.3f}, {init_moment[1]:.3f}, {init_moment[2]:.3f}) A·m²\n")
            self.text_result.insert(tk.END, f"学习率: 位置={lr_pos}, 磁矩={lr_moment}\n")
            self.text_result.insert(tk.END, f"最大迭代次数: {max_iter}\n")
            
            # 添加一个进度提示
            progress_label = ttk.Label(self.root, text="正在求解，请稍候...")
            progress_label.pack()
            self.root.update()
            
            # 使用多起始点优化方法
            self.opt_dipole, self.error_history = solve_dipole_multistart(
                sensors=self.sensors,
                init_pos=init_pos,
                init_moment=init_moment,
                n_starts=5,  # 尝试5个不同的起始点
                n_iter=min(2000, max_iter // 2)  # 每个起始点最多2000次迭代
            )
            
            # 如果多起始点方法失败，尝试单个梯度下降
            if not self.opt_dipole:
                self.text_result.insert(tk.END, "\n多起始点方法失败，尝试标准梯度下降...\n")
                self.opt_dipole, self.error_history = gradient_descent_solve(
                    sensors=self.sensors,
                    init_pos=init_pos,
                    init_moment=init_moment,
                    lr_pos=lr_pos,
                    lr_moment=lr_moment,
                    max_iter=max_iter
                )
            
            # 移除进度提示
            progress_label.destroy()
            
            if self.opt_dipole:
                self._show_solve_result()
                self._plot_loss_curve()
                self._update_3d_plot()
                
                # 检查结果是否合理
                pos_norm = np.linalg.norm([self.opt_dipole.pos_x, self.opt_dipole.pos_y, self.opt_dipole.pos_z])
                moment_norm = np.linalg.norm([self.opt_dipole.m_x, self.opt_dipole.m_y, self.opt_dipole.m_z])
                
                if pos_norm > 0.5 or abs(self.opt_dipole.pos_x) > 0.5 or abs(self.opt_dipole.pos_y) > 0.5 or abs(self.opt_dipole.pos_z) > 0.5:
                    self.text_result.insert(tk.END, "\n警告: 求解位置可能不合理！\n")
                    self.text_result.insert(tk.END, f"位置模长: {pos_norm:.3f} m\n")
                    
                    # 尝试解析方法
                    self.text_result.insert(tk.END, "\n尝试解析方法...\n")
                    analytic_dipole = solve_dipole_analytic(self.sensors)
                    if analytic_dipole:
                        analytic_loss = calculate_loss(analytic_dipole, self.sensors)
                        self.text_result.insert(tk.END, f"解析法损失: {analytic_loss:.6f} uT²\n")
                        
                        if analytic_loss < self.error_history[-1]:
                            self.text_result.insert(tk.END, "使用解析法结果\n")
                            self.opt_dipole = analytic_dipole
                            self.error_history.append(analytic_loss)
                            self._show_solve_result()
                            self._update_3d_plot()
                            
            else:
                self.text_result.insert(tk.END, "求解失败！尝试使用解析方法...\n")
                
                # 尝试解析方法
                analytic_dipole = solve_dipole_analytic(self.sensors)
                if analytic_dipole:
                    self.opt_dipole = analytic_dipole
                    analytic_loss = calculate_loss(analytic_dipole, self.sensors)
                    self.error_history = [analytic_loss, analytic_loss]
                    self._show_solve_result()
                    self._plot_loss_curve()
                    self._update_3d_plot()
                else:
                    self.text_result.insert(tk.END, "所有求解方法都失败了！\n")
                    messagebox.showerror("求解失败", "无法求解磁偶极子参数，请检查数据和参数设置。")
                    
        except ValueError as e:
            messagebox.showerror("参数错误", f"输入无效：{e}")
        except Exception as e:
            messagebox.showerror("求解错误", f"求解过程中出错：{e}")
            import traceback
            traceback.print_exc()
        
        self.text_result.see(tk.END)
    
    def _show_solve_result(self):
        """展示求解结果"""
        self.text_result.insert(tk.END, "\n===== 求解结果 =====\n")
        self.text_result.insert(tk.END, f"最优位置 (m)：x={self.opt_dipole.pos_x:.6f}, y={self.opt_dipole.pos_y:.6f}, z={self.opt_dipole.pos_z:.6f}\n")
        self.text_result.insert(tk.END, f"最优磁矩 (A·m²)：mx={self.opt_dipole.m_x:.6f}, my={self.opt_dipole.m_y:.6f}, mz={self.opt_dipole.m_z:.6f}\n")
        
        # 计算磁矩方向和大小
        moment_mag = np.sqrt(self.opt_dipole.m_x**2 + self.opt_dipole.m_y**2 + self.opt_dipole.m_z**2)
        direction = self.opt_dipole.get_dipole_direction()
        self.text_result.insert(tk.END, f"磁矩大小：{moment_mag:.6f} A·m²\n")
        self.text_result.insert(tk.END, f"磁矩方向：({direction[0]:.3f}, {direction[1]:.3f}, {direction[2]:.3f})\n")
        
        self.text_result.insert(tk.END, f"最终损失：{self.error_history[-1]:.6f} uT²\n")
        
        # 展示测量时间戳
        self.text_result.insert(tk.END, "\n===== 测量时间戳 =====\n")
        for sensor in self.sensors:
            self.text_result.insert(tk.END, f"传感器{sensor.sensor_id}：{sensor.measure_time}\n")
        
        # 真实值对比
        if self.test_dipole:
            pos_err = np.linalg.norm([
                self.opt_dipole.pos_x - self.test_dipole.pos_x,
                self.opt_dipole.pos_y - self.test_dipole.pos_y,
                self.opt_dipole.pos_z - self.test_dipole.pos_z
            ])
            moment_err = np.linalg.norm([
                self.opt_dipole.m_x - self.test_dipole.m_x,
                self.opt_dipole.m_y - self.test_dipole.m_y,
                self.opt_dipole.m_z - self.test_dipole.m_z
            ])
            self.text_result.insert(tk.END, f"\n位置误差 (m)：{pos_err:.6f}\n")
            self.text_result.insert(tk.END, f"磁矩误差 (A·m²)：{moment_err:.6f}\n")
            self.text_result.insert(tk.END, f"相对位置误差：{pos_err/np.linalg.norm([self.test_dipole.pos_x, self.test_dipole.pos_y, self.test_dipole.pos_z]):.2%}\n")
        
        self.text_result.insert(tk.END, "====================\n")
    
    def _plot_loss_curve(self):
        """绘制损失曲线"""
        self.ax_loss.clear()
        
        if len(self.error_history) > 0:
            # 使用对数坐标显示损失
            losses = np.array(self.error_history)
            self.ax_loss.plot(losses, color='blue', linewidth=2, label='损失')
            
            # 标记最小损失点
            min_idx = np.argmin(losses)
            self.ax_loss.plot(min_idx, losses[min_idx], 'ro', markersize=8, label=f'最小损失: {losses[min_idx]:.2e}')
            
            # 绘制收敛区域
            if len(losses) > 100:
                # 标记最后10%的迭代
                start_idx = int(0.9 * len(losses))
                self.ax_loss.axvspan(start_idx, len(losses)-1, alpha=0.2, color='green', label='收敛区域')
            
            self.ax_loss.set_xlabel("迭代次数")
            self.ax_loss.set_ylabel("损失 (uT²)")
            self.ax_loss.set_title("梯度下降损失变化曲线")
            self.ax_loss.set_yscale('log')  # 对数坐标
            self.ax_loss.grid(True, alpha=0.3, which='both')
            self.ax_loss.legend()
        
        self.fig_loss.tight_layout()
        self.canvas_loss.draw()
    
    def _update_3d_plot(self):
        """更新3D可视化"""
        self.ax_3d.clear()
        
        # 绘制双传感器
        sensor_x = [s.pos_x for s in self.sensors]
        sensor_y = [s.pos_y for s in self.sensors]
        sensor_z = [s.pos_z for s in self.sensors]
        
        # 使用不同颜色和形状区分传感器
        colors = ['red', 'green']
        markers = ['^', 's']
        
        for i, s in enumerate(self.sensors):
            self.ax_3d.scatter(s.pos_x, s.pos_y, s.pos_z, 
                             c=colors[i], s=200, marker=markers[i], 
                             label=f'传感器{s.sensor_id}', alpha=0.8)
            
            # 标注传感器ID和位置
            self.ax_3d.text(s.pos_x, s.pos_y, s.pos_z + 0.005, 
                          f'S{s.sensor_id}\n({s.pos_x:.2f},{s.pos_y:.2f},{s.pos_z:.2f})', 
                          fontsize=8)
        
        # 绘制真实磁偶极子
        if self.test_dipole:
            self.ax_3d.scatter(
                self.test_dipole.pos_x, self.test_dipole.pos_y, self.test_dipole.pos_z,
                c='green', s=250, label='真实磁偶极子', marker='o', alpha=0.6
            )
            self.ax_3d.text(self.test_dipole.pos_x, self.test_dipole.pos_y, self.test_dipole.pos_z + 0.005, 
                          '真实值', fontsize=9, color='green')
        
        # 绘制求解后的磁偶极子
        if self.opt_dipole:
            self.ax_3d.scatter(
                self.opt_dipole.pos_x, self.opt_dipole.pos_y, self.opt_dipole.pos_z,
                c='blue', s=250, label='求解磁偶极子', marker='*', alpha=0.8
            )
            self.ax_3d.text(self.opt_dipole.pos_x, self.opt_dipole.pos_y, self.opt_dipole.pos_z + 0.005, 
                          '求解值', fontsize=9, color='blue')
            
            # 绘制磁矩方向箭头
            moment_dir = self.opt_dipole.get_dipole_direction()
            arrow_length = 0.02
            self.ax_3d.quiver(
                self.opt_dipole.pos_x, self.opt_dipole.pos_y, self.opt_dipole.pos_z,
                moment_dir[0] * arrow_length, moment_dir[1] * arrow_length, moment_dir[2] * arrow_length,
                color='purple', label='磁矩方向', linewidth=2
            )
        
        # 绘制磁场矢量（双传感器）
        for s in self.sensors:
            Bx, By, Bz = s.get_measured_field()
            field_mag = np.sqrt(Bx**2 + By**2 + Bz**2)
            
            if field_mag > 1e-12:  # 只绘制有意义的磁场
                scale = 5000  # 放大便于观察
                self.ax_3d.quiver(
                    s.pos_x, s.pos_y, s.pos_z,
                    Bx*scale, By*scale, Bz*scale,
                    color='orange', alpha=0.7,
                    label='磁场矢量' if s.sensor_id == list(FIXED_SENSOR_POS.keys())[0] else ""
                )
        
        # 设置坐标轴和视角
        self.ax_3d.set_xlabel("X (m)")
        self.ax_3d.set_ylabel("Y (m)")
        self.ax_3d.set_zlabel("Z (m)")
        self.ax_3d.set_title("传感器与磁偶极子3D空间分布")
        
        # 设置合适的坐标范围
        all_x = sensor_x
        all_y = sensor_y
        all_z = sensor_z
        
        if self.opt_dipole:
            all_x.append(self.opt_dipole.pos_x)
            all_y.append(self.opt_dipole.pos_y)
            all_z.append(self.opt_dipole.pos_z)
        
        if self.test_dipole:
            all_x.append(self.test_dipole.pos_x)
            all_y.append(self.test_dipole.pos_y)
            all_z.append(self.test_dipole.pos_z)
        
        # 计算合适的显示范围
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        z_min, z_max = min(all_z), max(all_z)
        
        # 添加边界
        margin = 0.05
        self.ax_3d.set_xlim(x_min - margin, x_max + margin)
        self.ax_3d.set_ylim(y_min - margin, y_max + margin)
        self.ax_3d.set_zlim(z_min - margin, z_max + margin)
        
        # 设置视角
        self.ax_3d.view_init(elev=25, azim=45)
        
        # 添加图例
        self.ax_3d.legend(loc='upper left', fontsize=8)
        
        # 添加网格
        self.ax_3d.grid(True, alpha=0.3)
        
        self.fig_3d.tight_layout()
        self.canvas_3d.draw()
    
    def _batch_load_data(self):
        """批量加载数据文件夹"""
        folder_path = filedialog.askdirectory(title="选择数据文件夹")
        if not folder_path:
            return
        
        # 搜索文件夹中的数据文件
        import glob
        data_files = []
        for ext in ['*.txt', '*.csv', '*.xlsx', '*.xls']:
            data_files.extend(glob.glob(os.path.join(folder_path, ext)))
        
        if len(data_files) == 0:
            messagebox.showinfo("提示", "文件夹中没有找到数据文件！")
            return
        
        self.text_batch.delete(1.0, tk.END)
        self.text_batch.insert(tk.END, f"找到{len(data_files)}个数据文件：\n")
        for file in data_files:
            self.text_batch.insert(tk.END, f"  {os.path.basename(file)}\n")
        
        messagebox.showinfo("成功", f"找到{len(data_files)}个数据文件！")
    
    def _run_parameter_scan(self):
        """执行参数扫描"""
        # 这里可以添加参数扫描逻辑
        messagebox.showinfo("提示", "参数扫描功能待实现")
    
    def _export_results(self):
        """导出求解结果"""
        if self.opt_dipole is None:
            messagebox.showwarning("警告", "没有求解结果可以导出！")
            return
        
        # 选择保存文件
        file_path = filedialog.asksaveasfilename(
            title="保存结果",
            defaultextension=".csv",
            filetypes=[("CSV文件", "*.csv"), ("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            # 准备导出数据
            export_data = {
                '参数': ['位置X (m)', '位置Y (m)', '位置Z (m)', 
                       '磁矩X (A·m²)', '磁矩Y (A·m²)', '磁矩Z (A·m²)',
                       '磁矩大小 (A·m²)', '最终损失 (uT²)'],
                '值': [self.opt_dipole.pos_x, self.opt_dipole.pos_y, self.opt_dipole.pos_z,
                      self.opt_dipole.m_x, self.opt_dipole.m_y, self.opt_dipole.m_z,
                      np.sqrt(self.opt_dipole.m_x**2 + self.opt_dipole.m_y**2 + self.opt_dipole.m_z**2),
                      self.error_history[-1] if self.error_history else 0]
            }
            
            df = pd.DataFrame(export_data)
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            # 保存损失历史
            if len(self.error_history) > 0:
                loss_file = file_path.replace('.csv', '_loss_history.csv')
                loss_df = pd.DataFrame({'迭代次数': range(len(self.error_history)), '损失值': self.error_history})
                loss_df.to_csv(loss_file, index=False)
            
            messagebox.showinfo("成功", f"结果已导出到：\n{file_path}")
            
        except Exception as e:
            messagebox.showerror("导出失败", f"导出结果时出错：{e}")
def _verify_solution(self):
    """验证求解结果的合理性"""
    if not self.opt_dipole or len(self.sensors) == 0:
        return
    
    self.text_result.insert(tk.END, "\n===== 验证求解结果 =====\n")
    
    # 计算预测磁场与测量磁场的差异
    total_error = 0
    for sensor in self.sensors:
        # 保存原始测量值
        B_meas = np.array([sensor.Bx, sensor.By, sensor.Bz])
        
        # 计算预测值
        temp_sensor = MagneticSensor(sensor_id=sensor.sensor_id, 
                                     pos_x=sensor.pos_x, pos_y=sensor.pos_y, pos_z=sensor.pos_z)
        temp_sensor.measure_field(self.opt_dipole)
        B_pred = np.array([temp_sensor.Bx, temp_sensor.By, temp_sensor.Bz])
        
        # 计算误差
        error = np.linalg.norm(B_pred - B_meas) * 1e6  # 转换为uT
        total_error += error
        
        self.text_result.insert(tk.END, f"传感器{sensor.sensor_id}: ")
        self.text_result.insert(tk.END, f"误差={error:.2f} uT, ")
        self.text_result.insert(tk.END, f"测量={B_meas[0]*1e6:.1f}, {B_meas[1]*1e6:.1f}, {B_meas[2]*1e6:.1f} uT, ")
        self.text_result.insert(tk.END, f"预测={B_pred[0]*1e6:.1f}, {B_pred[1]*1e6:.1f}, {B_pred[2]*1e6:.1f} uT\n")
    
    avg_error = total_error / len(self.sensors)
    self.text_result.insert(tk.END, f"平均磁场误差: {avg_error:.2f} uT\n")
    
    # 判断是否合理
    if avg_error > 10:  # 如果平均误差超过10uT，可能有问题
        self.text_result.insert(tk.END, "警告: 磁场预测误差较大！\n")
    else:
        self.text_result.insert(tk.END, "结果合理: 磁场预测误差较小。\n")
    
    self.text_result.insert(tk.END, "====================\n")
    
    # 在3D图中添加验证信息
    self._update_3d_plot()