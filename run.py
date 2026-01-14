
#!/usr/bin/env python3
"""
磁偶极子定位系统 - 主启动文件
=========================

这是一个简单的启动脚本，用于启动磁偶极子定位系统的GUI界面。
"""

import sys
import os

# 添加当前目录到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    """启动系统"""
    print("正在启动磁偶极子定位与磁矩求解系统...")
    
    try:
        # 尝试从用户调用模块启动
        from magnetic_solver import launch_gui
        success = launch_gui()
        
        if not success:
            print("启动失败，尝试直接导入...")
            # 备用方案：直接导入并启动
            from tkinter import Tk
            from magnetic_gui import MagneticSimulationGUI
            
            root = Tk()
            app = MagneticSimulationGUI(root)
            root.mainloop()
            
    except ImportError as e:
        print(f"导入模块失败: {e}")
        print("请确保以下文件存在于当前目录:")
        print("  - magnetic_gui.py")
        print("  - base_define.py")
        print("  - magnetic_solver.py")
        return 1
    except Exception as e:
        print(f"启动过程中出现错误: {e}")
        return 1
    
    print("系统已关闭")
    return 0

if __name__ == "__main__":
    sys.exit(main())
