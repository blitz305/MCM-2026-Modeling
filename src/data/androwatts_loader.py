"""
AndroWatts数据集加载器
======================
加载Zenodo上的AndroWatts手机功耗数据集

数据来源: "Power Efficiency Unpacked: Modeling Per-Component Power Consumption in Mobile Devices"
许可证: CC BY 4.0

数据包含1000个测试样本，每个样本测量了手机各组件的功耗
"""

import os
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from pathlib import Path


@dataclass
class PowerMeasurement:
    """单次功耗测量"""
    test_id: int
    
    # 设备状态
    brightness: float              # 屏幕亮度 [0-100]
    temperature: float             # SoC温度 (°C)
    battery_percent: float         # 电池百分比
    
    # 各组件功耗 (mW)
    display_power: float = 0.0
    cpu_big_power: float = 0.0
    cpu_mid_power: float = 0.0
    cpu_little_power: float = 0.0
    gpu_power: float = 0.0
    wifi_bt_power: float = 0.0
    cellular_power: float = 0.0
    gps_power: float = 0.0
    camera_power: float = 0.0
    memory_power: float = 0.0
    sensor_power: float = 0.0
    
    # CPU频率 (GHz)
    cpu_big_freq: float = 0.0
    cpu_mid_freq: float = 0.0
    cpu_little_freq: float = 0.0
    
    # 电池放电
    discharge_rate: float = 0.0    # A*s
    
    @property
    def total_cpu_power(self) -> float:
        """CPU总功耗"""
        return self.cpu_big_power + self.cpu_mid_power + self.cpu_little_power
    
    @property
    def total_power(self) -> float:
        """总功耗"""
        return (self.display_power + self.total_cpu_power + self.gpu_power +
                self.wifi_bt_power + self.cellular_power + self.gps_power +
                self.camera_power + self.memory_power + self.sensor_power)


@dataclass
class AndroWattsData:
    """AndroWatts数据集"""
    measurements: List[PowerMeasurement] = field(default_factory=list)
    
    @property
    def n_samples(self) -> int:
        return len(self.measurements)
    
    def get_component_array(self, component: str) -> np.ndarray:
        """获取指定组件的功耗数组"""
        attr_map = {
            'display': 'display_power',
            'cpu': 'total_cpu_power',
            'cpu_big': 'cpu_big_power',
            'cpu_mid': 'cpu_mid_power',
            'cpu_little': 'cpu_little_power',
            'gpu': 'gpu_power',
            'wifi': 'wifi_bt_power',
            'cellular': 'cellular_power',
            'gps': 'gps_power',
            'camera': 'camera_power',
            'memory': 'memory_power',
            'sensor': 'sensor_power',
            'total': 'total_power',
        }
        attr = attr_map.get(component.lower(), component)
        return np.array([getattr(m, attr) for m in self.measurements])
    
    def get_brightness_array(self) -> np.ndarray:
        return np.array([m.brightness for m in self.measurements])
    
    def get_temperature_array(self) -> np.ndarray:
        return np.array([m.temperature for m in self.measurements])
    
    def to_dataframe(self) -> pd.DataFrame:
        """转换为DataFrame"""
        data = []
        for m in self.measurements:
            data.append({
                'brightness': m.brightness,
                'temperature': m.temperature,
                'display_power': m.display_power,
                'cpu_big_power': m.cpu_big_power,
                'cpu_mid_power': m.cpu_mid_power,
                'cpu_little_power': m.cpu_little_power,
                'gpu_power': m.gpu_power,
                'wifi_bt_power': m.wifi_bt_power,
                'cellular_power': m.cellular_power,
                'gps_power': m.gps_power,
                'camera_power': m.camera_power,
                'total_cpu_power': m.total_cpu_power,
                'total_power': m.total_power,
            })
        return pd.DataFrame(data)


class AndroWattsLoader:
    """AndroWatts数据加载器"""
    
    def __init__(self, data_dir: str):
        """
        初始化加载器
        
        Args:
            data_dir: 数据目录 (包含material/res_test/aggregated.csv)
        """
        self.data_dir = Path(data_dir)
        self.csv_path = self.data_dir / 'material' / 'res_test' / 'aggregated.csv'
        
        if not self.csv_path.exists():
            raise FileNotFoundError(f"未找到数据文件: {self.csv_path}")
        
        self._df = None
        self._data = None
    
    def _load_csv(self) -> pd.DataFrame:
        """加载CSV文件"""
        if self._df is None:
            self._df = pd.read_csv(self.csv_path)
        return self._df
    
    def load(self) -> AndroWattsData:
        """加载完整数据集"""
        if self._data is not None:
            return self._data
        
        df = self._load_csv()
        measurements = []
        
        for idx, row in df.iterrows():
            # 安全获取数值
            def safe_float(val, default=0.0):
                try:
                    return float(val)
                except:
                    return default
            
            # 功耗单位转换: uW -> mW
            m = PowerMeasurement(
                test_id=int(row.get('ID', idx)),
                brightness=safe_float(row.get('Brightness', 50)),
                temperature=safe_float(row.get('AVG_SOC_TEMP', 30000)) / 1000,  # mC -> C
                battery_percent=safe_float(row.get('BATTERY__PERCENT', 100)),
                
                # 各组件功耗 (uW -> mW)
                display_power=safe_float(row.get('Display_ENERGY_UW', 0)) / 1000,
                cpu_big_power=safe_float(row.get('CPU_BIG_ENERGY_UW', 0)) / 1000,
                cpu_mid_power=safe_float(row.get('CPU_MID_ENERGY_UW', 0)) / 1000,
                cpu_little_power=safe_float(row.get('CPU_LITTLE_ENERGY_UW', 0)) / 1000,
                gpu_power=safe_float(row.get('GPU_ENERGY_UW', 0)) / 1000,
                wifi_bt_power=safe_float(row.get('WLANBT_ENERGY_UW', 0)) / 1000,
                cellular_power=safe_float(row.get('CELLULAR_ENERGY_UW', 0)) / 1000,
                gps_power=safe_float(row.get('GPS_ENERGY_UW', 0)) / 1000,
                camera_power=safe_float(row.get('Camera_ENERGY_UW', 0)) / 1000,
                memory_power=safe_float(row.get('Memory_ENERGY_UW', 0)) / 1000,
                sensor_power=safe_float(row.get('Sensor_ENERGY_UW', 0)) / 1000,
                
                # CPU频率 (kHz -> GHz)
                cpu_big_freq=safe_float(row.get('CPU_BIG_FREQ_KHz', 0)) / 1e6,
                cpu_mid_freq=safe_float(row.get('CPU_MID_FREQ_KHz', 0)) / 1e6,
                cpu_little_freq=safe_float(row.get('CPU_LITTLE_FREQ_KHz', 0)) / 1e6,
                
                # 放电率
                discharge_rate=safe_float(row.get('BATTERY_DISCHARGE_RATE_UAS', 0)) / 1e6,
            )
            measurements.append(m)
        
        self._data = AndroWattsData(measurements=measurements)
        return self._data
    
    def get_raw_dataframe(self) -> pd.DataFrame:
        """获取原始DataFrame"""
        return self._load_csv()
    
    def summary(self) -> str:
        """数据集摘要"""
        data = self.load()
        df = data.to_dataframe()
        
        lines = [
            "=" * 60,
            "AndroWatts Dataset Summary",
            "=" * 60,
            f"Samples: {data.n_samples}",
            f"Data source: {self.csv_path}",
            "",
            "Component Power Statistics (mW):",
            "-" * 40,
        ]
        
        for col in ['display_power', 'total_cpu_power', 'gpu_power', 
                    'wifi_bt_power', 'gps_power', 'cellular_power']:
            if col in df.columns:
                vals = df[col]
                lines.append(f"  {col:20s}: mean={vals.mean():8.1f}, std={vals.std():8.1f}")
        
        lines.extend([
            "",
            f"Total power: mean={df['total_power'].mean():.1f} mW, range=[{df['total_power'].min():.1f}, {df['total_power'].max():.1f}]",
            "=" * 60,
        ])
        
        return "\n".join(lines)


def test_loader():
    """测试加载器"""
    data_dir = r"E:\MCM\AndroWatts（Zenodo，CC BY 4.0）"
    loader = AndroWattsLoader(data_dir)
    print(loader.summary())
    
    data = loader.load()
    print(f"\nFirst measurement:")
    print(f"  Brightness: {data.measurements[0].brightness}")
    print(f"  Display power: {data.measurements[0].display_power:.1f} mW")
    print(f"  Total CPU power: {data.measurements[0].total_cpu_power:.1f} mW")


if __name__ == "__main__":
    test_loader()
