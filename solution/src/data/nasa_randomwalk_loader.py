"""
NASA随机使用数据集加载器 (MAT格式)
================================
加载MAT格式的随机电池使用数据

数据集包含多种实验条件:
- RW_Skewed_High_Room_Temp: 室温下偏高负载
- RW_Skewed_Low_Room_Temp: 室温下偏低负载  
- RW_Skewed_High_40C: 40°C下偏高负载
- RW_Skewed_Low_40C: 40°C下偏低负载
- Battery_Uniform_Distribution: 均匀分布放电
"""

import os
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

try:
    from scipy.io import loadmat
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not installed. MAT file loading disabled.")


@dataclass
class RandomWalkStep:
    """随机游走中的单步数据"""
    step_type: str              # 'charge', 'discharge', 'rest'
    duration: float             # 持续时间 (s)
    current: float              # 电流 (A), 放电为负
    voltage_start: float        # 起始电压 (V)
    voltage_end: float          # 结束电压 (V)
    temperature: float          # 温度 (°C)
    soc_start: float            # 起始SOC
    soc_end: float              # 结束SOC


@dataclass
class RandomWalkCycle:
    """随机游走循环数据"""
    cycle_id: int
    battery_id: str
    temperature: float          # 环境温度 (°C)
    
    # 时序数据
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    voltage: np.ndarray = field(default_factory=lambda: np.array([]))
    current: np.ndarray = field(default_factory=lambda: np.array([]))
    cell_temperature: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # 容量信息
    charge_capacity: Optional[float] = None    # 充电容量 (Ah)
    discharge_capacity: Optional[float] = None  # 放电容量 (Ah)
    
    # 步骤序列
    steps: List[RandomWalkStep] = field(default_factory=list)


@dataclass
class RandomWalkBattery:
    """随机游走电池完整数据"""
    battery_id: str
    experiment_type: str        # 实验类型
    ambient_temperature: float  # 环境温度
    cycles: List[RandomWalkCycle] = field(default_factory=list)
    
    @property
    def capacity_trajectory(self) -> Tuple[np.ndarray, np.ndarray]:
        """容量衰减轨迹"""
        cycle_nums = np.arange(len(self.cycles))
        capacities = np.array([c.discharge_capacity for c in self.cycles 
                               if c.discharge_capacity is not None])
        return cycle_nums[:len(capacities)], capacities
    
    @property
    def n_cycles(self) -> int:
        return len(self.cycles)


class NASARandomWalkLoader:
    """NASA随机使用数据集加载器"""
    
    # 数据集子目录映射
    DATASETS = {
        'high_rt': 'RW_Skewed_High_Room_Temp_DataSet_2Post/RW_Skewed_High_Room_Temp_DataSet_2Post',
        'low_rt': 'RW_Skewed_Low_Room_Temp_DataSet_2Post/RW_Skewed_Low_Room_Temp_DataSet_2Post', 
        'high_40c': 'RW_Skewed_High_40C_DataSet_2Post/RW_Skewed_High_40C_DataSet_2Post',
        'low_40c': 'RW_Skewed_Low_40C_DataSet_2Post/RW_Skewed_Low_40C_DataSet_2Post',
        'uniform_discharge': 'Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post',
        'uniform_charge': 'Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post',
        'uniform_variable': 'Battery_Uniform_Distribution_Variable_Charge_Room_Temp_DataSet_2Post'
    }
    
    def __init__(self, data_dir: str):
        """
        初始化加载器
        
        Args:
            data_dir: 数据集根目录 (dataset/dataset/)
        """
        if not HAS_SCIPY:
            raise ImportError("需要scipy来加载MAT文件。请运行: pip install scipy")
        
        self.data_dir = Path(data_dir)
        
        # 验证路径
        if not self.data_dir.exists():
            raise FileNotFoundError(f"数据目录不存在: {self.data_dir}")
        
        # 扫描可用数据集
        self.available_datasets = self._scan_datasets()
    
    def _scan_datasets(self) -> Dict[str, Path]:
        """扫描可用的数据集"""
        available = {}
        
        for name, subpath in self.DATASETS.items():
            full_path = self.data_dir / subpath / 'data' / 'Matlab'
            if full_path.exists():
                mat_files = list(full_path.glob('*.mat'))
                if mat_files:
                    available[name] = full_path
        
        return available
    
    @property
    def dataset_names(self) -> List[str]:
        """可用数据集名称列表"""
        return list(self.available_datasets.keys())
    
    def list_batteries(self, dataset_name: str) -> List[str]:
        """
        列出指定数据集中的电池
        
        Args:
            dataset_name: 数据集名称 (如 'high_rt')
            
        Returns:
            电池文件名列表
        """
        if dataset_name not in self.available_datasets:
            raise ValueError(f"数据集 {dataset_name} 不可用。可用: {self.dataset_names}")
        
        mat_path = self.available_datasets[dataset_name]
        return [f.stem for f in mat_path.glob('*.mat')]
    
    def load_mat_file(self, dataset_name: str, battery_name: str) -> Dict[str, Any]:
        """
        加载原始MAT文件
        
        Args:
            dataset_name: 数据集名称
            battery_name: 电池名称 (如 'RW17')
            
        Returns:
            MAT文件内容字典
        """
        if dataset_name not in self.available_datasets:
            raise ValueError(f"数据集 {dataset_name} 不可用")
        
        mat_path = self.available_datasets[dataset_name] / f"{battery_name}.mat"
        
        if not mat_path.exists():
            raise FileNotFoundError(f"MAT文件不存在: {mat_path}")
        
        return loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    
    def load_battery(self, dataset_name: str, battery_name: str) -> RandomWalkBattery:
        """
        加载并解析电池数据
        
        Args:
            dataset_name: 数据集名称
            battery_name: 电池名称
            
        Returns:
            RandomWalkBattery对象
        """
        raw_data = self.load_mat_file(dataset_name, battery_name)
        
        # 确定环境温度
        if '40c' in dataset_name:
            ambient_temp = 40.0
        else:
            ambient_temp = 25.0
        
        battery = RandomWalkBattery(
            battery_id=battery_name,
            experiment_type=dataset_name,
            ambient_temperature=ambient_temp
        )
        
        # 解析MAT结构
        # NASA随机使用数据的MAT结构通常包含:
        # - data.step 或 cycle 结构数组
        # - 每个step包含 time, voltage, current, temperature等
        
        try:
            data = raw_data.get(battery_name, None)
            if data is None:
                # 尝试其他常见键名
                for key in raw_data.keys():
                    if not key.startswith('_'):
                        data = raw_data[key]
                        break
            
            if data is not None:
                battery = self._parse_battery_data(data, battery)
        except Exception as e:
            print(f"Warning: 解析 {battery_name} 时出错: {e}")
        
        return battery
    
    def _parse_battery_data(self, data: Any, battery: RandomWalkBattery) -> RandomWalkBattery:
        """解析电池数据结构"""
        # MAT文件结构可能因版本不同而有差异
        # 这里提供通用解析逻辑
        
        try:
            # 尝试获取cycle或step数据
            if hasattr(data, 'cycle'):
                cycles_data = data.cycle
            elif hasattr(data, 'step'):
                cycles_data = data.step
            else:
                # 数据可能是直接的时序数组
                cycles_data = [data]
            
            # 确保是可迭代的
            if not hasattr(cycles_data, '__iter__'):
                cycles_data = [cycles_data]
            
            for i, cycle_data in enumerate(cycles_data):
                cycle = self._parse_cycle(cycle_data, i, battery.battery_id)
                if cycle is not None:
                    battery.cycles.append(cycle)
                    
        except Exception as e:
            print(f"解析周期数据时出错: {e}")
        
        return battery
    
    def _parse_cycle(self, cycle_data: Any, cycle_id: int, battery_id: str) -> Optional[RandomWalkCycle]:
        """解析单个循环数据"""
        try:
            cycle = RandomWalkCycle(
                cycle_id=cycle_id,
                battery_id=battery_id,
                temperature=25.0  # 默认温度
            )
            
            # 尝试提取时序数据
            if hasattr(cycle_data, 'data'):
                data = cycle_data.data
            else:
                data = cycle_data
            
            # 提取各字段
            if hasattr(data, 'Voltage') or hasattr(data, 'Voltage_measured'):
                v = getattr(data, 'Voltage', None) or getattr(data, 'Voltage_measured', None)
                cycle.voltage = np.atleast_1d(v)
            
            if hasattr(data, 'Current') or hasattr(data, 'Current_measured'):
                i = getattr(data, 'Current', None) or getattr(data, 'Current_measured', None)
                cycle.current = np.atleast_1d(i)
            
            if hasattr(data, 'Time'):
                cycle.time = np.atleast_1d(data.Time)
            
            if hasattr(data, 'Temperature') or hasattr(data, 'Temperature_measured'):
                t = getattr(data, 'Temperature', None) or getattr(data, 'Temperature_measured', None)
                cycle.cell_temperature = np.atleast_1d(t)
                cycle.temperature = np.mean(cycle.cell_temperature)
            
            # 计算容量
            if len(cycle.current) > 0 and len(cycle.time) > 0:
                dt = np.diff(cycle.time)
                if len(dt) > 0:
                    i_avg = (cycle.current[:-1] + cycle.current[1:]) / 2
                    # 放电容量 (电流为负时)
                    discharge_mask = i_avg < 0
                    if np.any(discharge_mask):
                        cycle.discharge_capacity = -np.sum(i_avg[discharge_mask] * dt[discharge_mask]) / 3600
                    # 充电容量
                    charge_mask = i_avg > 0
                    if np.any(charge_mask):
                        cycle.charge_capacity = np.sum(i_avg[charge_mask] * dt[charge_mask]) / 3600
            
            return cycle
            
        except Exception as e:
            print(f"解析循环 {cycle_id} 时出错: {e}")
            return None
    
    def get_sample_data(self, dataset_name: str = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取样本数据用于快速测试
        
        Returns:
            (time, voltage, current) 元组
        """
        if dataset_name is None:
            if self.available_datasets:
                dataset_name = list(self.available_datasets.keys())[0]
            else:
                raise ValueError("没有可用的数据集")
        
        batteries = self.list_batteries(dataset_name)
        if not batteries:
            raise ValueError(f"数据集 {dataset_name} 中没有电池数据")
        
        battery = self.load_battery(dataset_name, batteries[0])
        
        if battery.cycles and len(battery.cycles[0].voltage) > 0:
            cycle = battery.cycles[0]
            return cycle.time, cycle.voltage, cycle.current
        
        return np.array([]), np.array([]), np.array([])
    
    def summary(self) -> str:
        """数据集摘要"""
        lines = [
            "=" * 60,
            "NASA随机使用数据集摘要",
            "=" * 60,
            f"数据目录: {self.data_dir}",
            f"可用数据集数: {len(self.available_datasets)}",
            ""
        ]
        
        for name, path in self.available_datasets.items():
            batteries = self.list_batteries(name)
            lines.append(f"  {name}: {len(batteries)} 个电池")
            lines.append(f"    电池列表: {', '.join(batteries)}")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


def test_loader():
    """测试加载器"""
    data_dir = r"E:\MCM\NASA随机电池使用数据集\dataset\dataset"
    
    try:
        loader = NASARandomWalkLoader(data_dir)
        print(loader.summary())
        
        # 尝试加载一个电池
        if loader.available_datasets:
            dataset = loader.dataset_names[0]
            batteries = loader.list_batteries(dataset)
            
            if batteries:
                print(f"\n加载 {dataset}/{batteries[0]}...")
                battery = loader.load_battery(dataset, batteries[0])
                print(f"  循环数: {battery.n_cycles}")
                
                if battery.cycles:
                    cycle = battery.cycles[0]
                    print(f"  第一个循环数据点: {len(cycle.voltage)}")
    except Exception as e:
        print(f"测试失败: {e}")


if __name__ == "__main__":
    test_loader()
