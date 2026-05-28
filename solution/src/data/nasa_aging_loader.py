"""
NASA电池老化数据集加载器
========================
加载已清洗的CSV格式电池循环数据

数据集结构:
- metadata.csv: 每个循环的元信息(容量、内阻等)
- data/*.csv: 每个循环的时序数据(电压、电流、温度)
"""

import os
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path


@dataclass
class BatteryCycle:
    """单个电池循环数据"""
    uid: int                          # 唯一标识
    battery_id: str                   # 电池编号 (B0005, B0006, ...)
    test_id: int                      # 测试序号
    cycle_type: str                   # 循环类型: charge/discharge/impedance
    ambient_temperature: float        # 环境温度 (°C)
    
    # 时序数据
    time: np.ndarray = field(default_factory=lambda: np.array([]))           # 时间 (s)
    voltage: np.ndarray = field(default_factory=lambda: np.array([]))        # 电压 (V)
    current: np.ndarray = field(default_factory=lambda: np.array([]))        # 电流 (A)
    temperature: np.ndarray = field(default_factory=lambda: np.array([]))    # 温度 (°C)
    
    # 放电循环特有
    capacity: Optional[float] = None  # 放电容量 (Ah)
    
    # 阻抗测量特有
    Re: Optional[float] = None        # 电解液电阻 (Ω)
    Rct: Optional[float] = None       # 电荷转移电阻 (Ω)
    
    @property
    def duration(self) -> float:
        """循环持续时间 (s)"""
        if len(self.time) > 0:
            return self.time[-1] - self.time[0]
        return 0.0
    
    @property
    def avg_voltage(self) -> float:
        """平均电压"""
        if len(self.voltage) > 0:
            return np.mean(self.voltage)
        return 0.0
    
    @property
    def avg_current(self) -> float:
        """平均电流"""
        if len(self.current) > 0:
            return np.mean(self.current)
        return 0.0


@dataclass 
class BatteryData:
    """单个电池的完整数据"""
    battery_id: str
    cycles: List[BatteryCycle] = field(default_factory=list)
    
    @property
    def discharge_cycles(self) -> List[BatteryCycle]:
        """获取所有放电循环"""
        return [c for c in self.cycles if c.cycle_type == 'discharge']
    
    @property
    def charge_cycles(self) -> List[BatteryCycle]:
        """获取所有充电循环"""
        return [c for c in self.cycles if c.cycle_type == 'charge']
    
    @property
    def impedance_cycles(self) -> List[BatteryCycle]:
        """获取所有阻抗测量"""
        return [c for c in self.cycles if c.cycle_type == 'impedance']
    
    @property
    def capacity_trajectory(self) -> Tuple[np.ndarray, np.ndarray]:
        """容量衰减轨迹 (循环次数, 容量)"""
        discharge = self.discharge_cycles
        cycles = np.arange(len(discharge))
        # 确保容量数据转换为float类型
        capacities = np.array([float(c.capacity) for c in discharge if c.capacity is not None], dtype=float)
        return cycles[:len(capacities)], capacities
    
    @property
    def resistance_trajectory(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """内阻变化轨迹 (测量次数, Re, Rct)"""
        impedance = self.impedance_cycles
        indices = np.arange(len(impedance))
        Re = np.array([float(c.Re) for c in impedance if c.Re is not None], dtype=float)
        Rct = np.array([float(c.Rct) for c in impedance if c.Rct is not None], dtype=float)
        return indices[:len(Re)], Re, Rct
    
    @property
    def initial_capacity(self) -> float:
        """初始容量"""
        caps = [float(c.capacity) for c in self.discharge_cycles if c.capacity is not None]
        return caps[0] if caps else 2.0  # 默认2Ah
    
    @property
    def eol_capacity(self) -> float:
        """寿命终止容量"""
        caps = [float(c.capacity) for c in self.discharge_cycles if c.capacity is not None]
        return caps[-1] if caps else 1.4
    
    @property
    def total_cycles(self) -> int:
        """总循环次数"""
        return len(self.discharge_cycles)


class NASAAgingDataLoader:
    """NASA电池老化数据集加载器"""
    
    def __init__(self, data_dir: str):
        """
        初始化加载器
        
        Args:
            data_dir: 数据集根目录 (包含metadata.csv和data/文件夹)
        """
        self.data_dir = Path(data_dir)
        self.metadata_path = self.data_dir / 'metadata.csv'
        self.data_path = self.data_dir / 'data'
        
        # 验证路径
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"未找到metadata.csv: {self.metadata_path}")
        if not self.data_path.exists():
            raise FileNotFoundError(f"未找到data目录: {self.data_path}")
        
        # 加载元数据
        self.metadata = self._load_metadata()
        
        # 电池数据缓存
        self._battery_cache: Dict[str, BatteryData] = {}
    
    def _load_metadata(self) -> pd.DataFrame:
        """加载元数据"""
        df = pd.read_csv(self.metadata_path)
        
        # 解析start_time列 (格式如 "[2010. 7. 21. 15. 0. 35.093]")
        # 暂时跳过时间解析，使用uid作为排序依据
        
        return df
    
    @property
    def battery_ids(self) -> List[str]:
        """获取所有电池ID列表"""
        return sorted(self.metadata['battery_id'].unique().tolist())
    
    def list_batteries(self) -> List[str]:
        """获取所有电池ID列表 (兼容方法)"""
        return self.battery_ids
    
    @property
    def n_batteries(self) -> int:
        """电池数量"""
        return len(self.battery_ids)
    
    @property
    def n_cycles(self) -> int:
        """总循环数"""
        return len(self.metadata)
    
    def get_battery_metadata(self, battery_id: str) -> pd.DataFrame:
        """获取指定电池的元数据"""
        return self.metadata[self.metadata['battery_id'] == battery_id].copy()
    
    def load_cycle(self, uid: int) -> BatteryCycle:
        """
        加载单个循环数据
        
        Args:
            uid: 循环唯一标识
            
        Returns:
            BatteryCycle对象
        """
        # 获取元数据
        meta = self.metadata[self.metadata['uid'] == uid].iloc[0]
        
        # 转换数值类型
        def safe_float(val):
            if val is None or pd.isna(val):
                return None
            try:
                return float(val)
            except:
                return None
        
        # 创建循环对象
        cycle = BatteryCycle(
            uid=uid,
            battery_id=meta['battery_id'],
            test_id=meta['test_id'],
            cycle_type=meta['type'],
            ambient_temperature=float(meta['ambient_temperature']) if pd.notna(meta.get('ambient_temperature')) else 25.0,
            capacity=safe_float(meta.get('Capacity')),
            Re=safe_float(meta.get('Re')),
            Rct=safe_float(meta.get('Rct'))
        )
        
        # 加载时序数据
        csv_path = self.data_path / meta['filename']
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            
            cycle.time = df['Time'].values if 'Time' in df.columns else np.array([])
            cycle.voltage = df['Voltage_measured'].values if 'Voltage_measured' in df.columns else np.array([])
            cycle.current = df['Current_measured'].values if 'Current_measured' in df.columns else np.array([])
            cycle.temperature = df['Temperature_measured'].values if 'Temperature_measured' in df.columns else np.array([])
        
        return cycle
    
    def load_battery(self, battery_id: str, use_cache: bool = True) -> BatteryData:
        """
        加载单个电池的完整数据
        
        Args:
            battery_id: 电池ID (如 'B0005')
            use_cache: 是否使用缓存
            
        Returns:
            BatteryData对象
        """
        if use_cache and battery_id in self._battery_cache:
            return self._battery_cache[battery_id]
        
        # 获取该电池的所有循环
        battery_meta = self.get_battery_metadata(battery_id)
        battery_meta = battery_meta.sort_values('uid')
        
        cycles = []
        for _, row in battery_meta.iterrows():
            cycle = self.load_cycle(row['uid'])
            cycles.append(cycle)
        
        battery_data = BatteryData(battery_id=battery_id, cycles=cycles)
        
        if use_cache:
            self._battery_cache[battery_id] = battery_data
        
        return battery_data
    
    def load_all_batteries(self, verbose: bool = True) -> Dict[str, BatteryData]:
        """
        加载所有电池数据
        
        Args:
            verbose: 是否打印进度
            
        Returns:
            {battery_id: BatteryData} 字典
        """
        batteries = {}
        
        for i, bid in enumerate(self.battery_ids):
            if verbose:
                print(f"加载电池 {bid} ({i+1}/{self.n_batteries})...")
            batteries[bid] = self.load_battery(bid)
        
        return batteries
    
    def get_capacity_data(self) -> pd.DataFrame:
        """
        提取所有电池的容量数据
        
        Returns:
            DataFrame with columns: battery_id, cycle, capacity, Re, Rct
        """
        discharge_data = self.metadata[self.metadata['type'] == 'discharge'].copy()
        
        # 为每个电池计算循环编号
        discharge_data['cycle'] = discharge_data.groupby('battery_id').cumcount()
        
        return discharge_data[['battery_id', 'cycle', 'Capacity', 'ambient_temperature']]
    
    def get_impedance_data(self) -> pd.DataFrame:
        """
        提取所有阻抗测量数据
        
        Returns:
            DataFrame with columns: battery_id, test_id, Re, Rct
        """
        impedance_data = self.metadata[self.metadata['type'] == 'impedance'].copy()
        return impedance_data[['battery_id', 'test_id', 'Re', 'Rct', 'ambient_temperature']]
    
    def get_sample_discharge_curve(self, battery_id: str, cycle_idx: int = 0) -> BatteryCycle:
        """
        获取指定电池的放电曲线样本
        
        Args:
            battery_id: 电池ID
            cycle_idx: 放电循环索引
            
        Returns:
            BatteryCycle对象
        """
        battery = self.load_battery(battery_id)
        discharge_cycles = battery.discharge_cycles
        
        if cycle_idx >= len(discharge_cycles):
            raise IndexError(f"循环索引 {cycle_idx} 超出范围 (共 {len(discharge_cycles)} 个放电循环)")
        
        return discharge_cycles[cycle_idx]
    
    def summary(self) -> str:
        """数据集摘要"""
        lines = [
            "=" * 60,
            "NASA电池老化数据集摘要",
            "=" * 60,
            f"数据目录: {self.data_dir}",
            f"电池数量: {self.n_batteries}",
            f"总循环数: {self.n_cycles}",
            f"电池列表: {', '.join(self.battery_ids)}",
            "",
            "循环类型统计:",
        ]
        
        for cycle_type in ['discharge', 'charge', 'impedance']:
            count = len(self.metadata[self.metadata['type'] == cycle_type])
            lines.append(f"  - {cycle_type}: {count}")
        
        # 容量范围
        capacities = self.metadata['Capacity'].dropna()
        if len(capacities) > 0:
            lines.append(f"\n容量范围: {capacities.min():.3f} - {capacities.max():.3f} Ah")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


def test_loader():
    """测试加载器"""
    data_dir = r"E:\MCM\NASA电池老化\cleaned_dataset"
    
    loader = NASAAgingDataLoader(data_dir)
    print(loader.summary())
    
    # 加载一个电池
    battery = loader.load_battery('B0005')
    print(f"\n电池 B0005:")
    print(f"  放电循环数: {len(battery.discharge_cycles)}")
    print(f"  充电循环数: {len(battery.charge_cycles)}")
    print(f"  阻抗测量数: {len(battery.impedance_cycles)}")
    
    # 容量轨迹
    cycles, caps = battery.capacity_trajectory
    print(f"  初始容量: {caps[0]:.3f} Ah")
    print(f"  终止容量: {caps[-1]:.3f} Ah")
    print(f"  容量衰减: {(1 - caps[-1]/caps[0])*100:.1f}%")
    
    # 加载一个放电曲线
    discharge = battery.discharge_cycles[0]
    print(f"\n第一个放电循环:")
    print(f"  持续时间: {discharge.duration:.0f} s")
    print(f"  数据点数: {len(discharge.time)}")
    print(f"  电压范围: {discharge.voltage.min():.2f} - {discharge.voltage.max():.2f} V")
    print(f"  平均电流: {abs(discharge.avg_current):.2f} A")


if __name__ == "__main__":
    test_loader()
