
#!/usr/bin/env python3
"""
磁偶极子定位与磁矩求解系统 - 用户调用模块
========================================

提供多种启动方式：
1. 直接启动GUI界面
2. 命令行启动
3. 作为模块被其他程序调用
"""

import sys
import os
import argparse
from tkinter import Tk

# 添加当前目录到系统路径，确保能正确导入模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from magnetic_gui import MagneticSimulationGUI

def launch_gui():
    """启动GUI界面"""
    try:
        root = Tk()
        app = MagneticSimulationGUI(root)
        print("磁偶极子定位系统GUI已启动")
        print("=" * 50)
        print("使用说明：")
        print("1. 点击'加载传感器数据'加载数据文件")
        print("2. 设置初始参数和学习率")
        print("3. 点击'开始梯度下降求解'进行求解")
        print("4. 在标签页中查看结果和图表")
        print("=" * 50)
        root.mainloop()
    except Exception as e:
        print(f"启动GUI失败: {e}")
        return False
    return True

def batch_process_data(file_path, output_dir=None):
    """
    批量处理数据文件（非GUI模式）
    
    参数:
        file_path: 数据文件路径
        output_dir: 结果输出目录（可选）
    
    返回:
        dict: 求解结果
    """
    print(f"批量处理数据文件: {file_path}")
    
    # 这里可以实现非GUI的数据处理逻辑
    # 暂时返回示例结果
    result = {
        "status": "success",
        "file": file_path,
        "position": [0.0, 0.0, 0.0],
        "moment": [0.0, 0.0, 0.0],
        "error": 0.0
    }
    
    return result

def export_results_to_file(results, output_path):
    """将结果导出到文件"""
    import json
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"结果已导出到: {output_path}")
        return True
    except Exception as e:
        print(f"导出失败: {e}")
        return False

def main():
    """主函数：处理命令行参数"""
    parser = argparse.ArgumentParser(
        description="磁偶极子定位与磁矩求解系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python magnetic_solver.py                 # 启动GUI界面
  python magnetic_solver.py --gui          # 启动GUI界面
  python magnetic_solver.py --batch data.csv --output results.json  # 批量处理
  
传感器数据格式:
  - 文本格式: 时间 设备名称(id=XX) Bx_uT By_uT Bz_uT
  - CSV格式: 时间,传感器ID,Bx_uT,By_uT,Bz_uT
  - Excel格式: 同上
  
支持的传感器ID:
  - 50: 位置 (0.1, 0.0, 0.0) m
  - 51: 位置 (0.0, 0.1, 0.0) m
        """
    )
    
    parser.add_argument(
        '--gui', 
        action='store_true', 
        help='启动GUI界面（默认模式）'
    )
    
    parser.add_argument(
        '--batch', 
        metavar='FILE', 
        type=str, 
        help='批量处理数据文件（非GUI模式）'
    )
    
    parser.add_argument(
        '--output', 
        metavar='OUTPUT', 
        type=str, 
        default='results.json',
        help='结果输出文件路径（默认: results.json）'
    )
    
    parser.add_argument(
        '--sensors', 
        metavar='IDS', 
        type=str, 
        default='50,51',
        help='传感器ID列表，逗号分隔（默认: 50,51）'
    )
    
    parser.add_argument(
        '--init-pos', 
        metavar='X,Y,Z', 
        type=str, 
        default='0.05,0.05,0.05',
        help='初始位置，逗号分隔（默认: 0.05,0.05,0.05）'
    )
    
    parser.add_argument(
        '--init-moment', 
        metavar='MX,MY,MZ', 
        type=str, 
        default='0.5,0.5,0.5',
        help='初始磁矩，逗号分隔（默认: 0.5,0.5,0.5）'
    )
    
    args = parser.parse_args()
    
    # 如果没有指定任何参数，默认启动GUI
    if not args.batch or args.gui:
        print("磁偶极子定位与磁矩求解系统")
        print("版本: 1.0.0")
        print("作者: 磁场反推磁偶极子位置系统")
        print("=" * 50)
        launch_gui()
    else:
        # 批量处理模式
        if not os.path.exists(args.batch):
            print(f"错误: 文件不存在: {args.batch}")
            return 1
        
        # 解析传感器ID
        try:
            sensor_ids = [int(id_str.strip()) for id_str in args.sensors.split(',')]
            print(f"使用传感器: {sensor_ids}")
        except:
            print(f"错误: 无效的传感器ID格式: {args.sensors}")
            return 1
        
        # 批量处理数据
        results = batch_process_data(args.batch)
        
        # 导出结果
        if results["status"] == "success":
            export_results_to_file(results, args.output)
        
        print("批量处理完成")
    
    return 0

def get_system_info():
    """获取系统信息"""
    import platform
    info = {
        "system": platform.system(),
        "python_version": platform.python_version(),
        "numpy_version": None,
        "pandas_version": None,
        "matplotlib_version": None
    }
    
    try:
        import numpy as np
        info["numpy_version"] = np.__version__
    except:
        pass
    
    try:
        import pandas as pd
        info["pandas_version"] = pd.__version__
    except:
        pass
    
    try:
        import matplotlib
        info["matplotlib_version"] = matplotlib.__version__
    except:
        pass
    
    return info

if __name__ == "__main__":
    # 检查依赖
    missing_deps = []
    try:
        import numpy as np
    except ImportError:
        missing_deps.append("numpy")
    
    try:
        import pandas as pd
    except ImportError:
        missing_deps.append("pandas")
    
    try:
        import matplotlib
    except ImportError:
        missing_deps.append("matplotlib")
    
    if missing_deps:
        print("错误: 缺少必要的依赖库:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\n请使用以下命令安装:")
        print("pip install numpy pandas matplotlib")
        sys.exit(1)
    
    # 运行主函数
    sys.exit(main())
