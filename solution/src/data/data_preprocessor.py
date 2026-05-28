"""
数据预处理模块
==============
提供电池数据的清洗、对齐和特征提取功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d


@dataclass
class ProcessedCycle:
    """处理后的循环数据"""
    time: np.ndarray              # 对齐后的时间 (s)
    voltage: np.ndarray           # 平滑后的电压 (V)
    current: np.ndarray           # 平滑后的电流 (A)
    temperature: np.ndarray       # 温度 (°C)
    soc: np.ndarray               # 计算的SOC [0,1]
    power: np.ndarray             # 功率 (W)
    
    # 提取的特征
    capacity: float               # 容量 (Ah)
    avg_voltage: float            # 平均电压
    avg_current: float            # 平均电流
    duration: float               # 持续时间 (s)
    energy: float                 # 能量 (Wh)


class DataPreprocessor:
    """电池数据预处理器"""
    
    def __init__(self, 
                 resample_dt: float = 1.0,
                 smooth_window: int = 11,
                 smooth_poly: int = 3):
        """
        初始化预处理器
        
        Args:
            resample_dt: 重采样时间间隔 (s)
            smooth_window: 平滑窗口大小 (奇数)
            smooth_poly: Savitzky-Golay多项式阶数
        """
        self.resample_dt = resample_dt
        self.smooth_window = smooth_window
        self.smooth_poly = smooth_poly
    
    def clean_data(self, 
                   time: np.ndarray,
                   voltage: np.ndarray, 
                   current: np.ndarray,
                   temperature: Optional[np.ndarray] = None) -> Tuple[np.ndarray, ...]:
        """
        数据清洗: 去除异常值和NaN
        
        Args:
            time: 时间序列
            voltage: 电压序列
            current: 电流序列
            temperature: 温度序列 (可选)
            
        Returns:
            清洗后的数据元组
        """
        # 转换为numpy数组
        time = np.asarray(time, dtype=float)
        voltage = np.asarray(voltage, dtype=float)
        current = np.asarray(current, dtype=float)
        
        if temperature is not None:
            temperature = np.asarray(temperature, dtype=float)
        
        # 创建有效数据掩码
        valid = np.isfinite(time) & np.isfinite(voltage) & np.isfinite(current)
        
        if temperature is not None:
            valid = valid & np.isfinite(temperature)
        
        # 电压范围检查 (锂电池: 2.5-4.3V)
        valid = valid & (voltage >= 2.0) & (voltage <= 4.5)
        
        # 电流范围检查 (合理范围: -10A to 10A)
        valid = valid & (np.abs(current) <= 10)
        
        # 时间单调递增检查
        time_diff = np.diff(time, prepend=time[0]-1)
        valid = valid & (time_diff > 0)
        
        # 应用掩码
        time = time[valid]
        voltage = voltage[valid]
        current = current[valid]
        
        if temperature is not None:
            temperature = temperature[valid]
            return time, voltage, current, temperature
        
        return time, voltage, current
    
    def smooth_data(self, data: np.ndarray) -> np.ndarray:
        """
        使用Savitzky-Golay滤波器平滑数据
        
        Args:
            data: 输入数据
            
        Returns:
            平滑后的数据
        """
        if len(data) < self.smooth_window:
            return data
        
        try:
            return savgol_filter(data, self.smooth_window, self.smooth_poly)
        except:
            return data
    
    def resample(self, 
                 time: np.ndarray,
                 *arrays: np.ndarray,
                 kind: str = 'linear') -> Tuple[np.ndarray, ...]:
        """
        重采样数据到均匀时间间隔
        
        Args:
            time: 原始时间序列
            *arrays: 要重采样的数据数组
            kind: 插值方法
            
        Returns:
            重采样后的数据元组 (new_time, resampled_arrays...)
        """
        if len(time) < 2:
            return (time,) + arrays
        
        # 创建新时间序列
        t_start = time[0]
        t_end = time[-1]
        new_time = np.arange(t_start, t_end, self.resample_dt)
        
        results = [new_time]
        
        for arr in arrays:
            if len(arr) != len(time):
                results.append(arr)
                continue
            
            try:
                f = interp1d(time, arr, kind=kind, fill_value='extrapolate')
                results.append(f(new_time))
            except:
                results.append(arr)
        
        return tuple(results)
    
    def calculate_soc(self, 
                      time: np.ndarray,
                      current: np.ndarray,
                      capacity_ah: float,
                      initial_soc: float = 1.0) -> np.ndarray:
        """
        通过库仑计数计算SOC
        
        Args:
            time: 时间序列 (s)
            current: 电流序列 (A), 放电为正
            capacity_ah: 电池容量 (Ah)
            initial_soc: 初始SOC
            
        Returns:
            SOC序列 [0,1]
        """
        if len(time) < 2:
            return np.array([initial_soc])
        
        dt = np.diff(time)  # 时间间隔 (s)
        i_avg = (current[:-1] + current[1:]) / 2  # 平均电流
        
        # 累积库仑量 (Ah)
        q_delta = i_avg * dt / 3600  # 转换为Ah
        q_cumsum = np.cumsum(q_delta)
        
        # SOC计算 (放电电流为正,SOC下降)
        soc = initial_soc - q_cumsum / capacity_ah
        soc = np.insert(soc, 0, initial_soc)
        
        # 限制在[0,1]范围
        soc = np.clip(soc, 0, 1)
        
        return soc
    
    def calculate_ocv_from_discharge(self,
                                     voltage: np.ndarray,
                                     current: np.ndarray,
                                     soc: np.ndarray,
                                     resistance: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        从放电曲线估算OCV-SOC关系
        
        使用: V_oc = V_terminal + I * R
        
        Args:
            voltage: 端电压序列
            current: 放电电流序列 (正值)
            soc: SOC序列
            resistance: 估计内阻 (Ω)
            
        Returns:
            (soc_sorted, ocv_sorted)
        """
        # 估算OCV
        ocv = voltage + current * resistance
        
        # 按SOC排序
        sort_idx = np.argsort(soc)
        soc_sorted = soc[sort_idx]
        ocv_sorted = ocv[sort_idx]
        
        # 移除重复SOC值
        _, unique_idx = np.unique(soc_sorted, return_index=True)
        soc_sorted = soc_sorted[unique_idx]
        ocv_sorted = ocv_sorted[unique_idx]
        
        return soc_sorted, ocv_sorted
    
    def process_cycle(self,
                      time: np.ndarray,
                      voltage: np.ndarray,
                      current: np.ndarray,
                      temperature: Optional[np.ndarray] = None,
                      capacity_ah: float = 2.0,
                      initial_soc: float = 1.0) -> ProcessedCycle:
        """
        完整处理一个循环数据
        
        Args:
            time, voltage, current: 原始数据
            temperature: 温度 (可选)
            capacity_ah: 电池标称容量
            initial_soc: 初始SOC
            
        Returns:
            ProcessedCycle对象
        """
        # 1. 数据清洗
        if temperature is not None:
            time, voltage, current, temperature = self.clean_data(
                time, voltage, current, temperature)
        else:
            time, voltage, current = self.clean_data(time, voltage, current)
            temperature = np.full_like(voltage, 25.0)  # 默认25°C
        
        if len(time) < 10:
            # 数据太少,返回空结果
            return ProcessedCycle(
                time=time, voltage=voltage, current=current,
                temperature=temperature, soc=np.array([initial_soc]),
                power=np.array([0]), capacity=0, avg_voltage=0,
                avg_current=0, duration=0, energy=0
            )
        
        # 2. 重采样
        time, voltage, current, temperature = self.resample(
            time, voltage, current, temperature)
        
        # 3. 平滑
        voltage = self.smooth_data(voltage)
        current = self.smooth_data(current)
        
        # 4. 计算SOC
        soc = self.calculate_soc(time, current, capacity_ah, initial_soc)
        
        # 5. 计算功率
        power = voltage * current  # W
        
        # 6. 计算特征
        duration = time[-1] - time[0]
        avg_voltage = np.mean(voltage)
        avg_current = np.mean(np.abs(current))
        
        # 容量计算 (Ah)
        dt = np.diff(time)
        i_avg = (np.abs(current[:-1]) + np.abs(current[1:])) / 2
        capacity = np.sum(i_avg * dt) / 3600
        
        # 能量计算 (Wh)
        p_avg = (np.abs(power[:-1]) + np.abs(power[1:])) / 2
        energy = np.sum(p_avg * dt) / 3600
        
        return ProcessedCycle(
            time=time,
            voltage=voltage,
            current=current,
            temperature=temperature,
            soc=soc,
            power=power,
            capacity=capacity,
            avg_voltage=avg_voltage,
            avg_current=avg_current,
            duration=duration,
            energy=energy
        )
    
    def extract_ocv_soc_pairs(self,
                              cycles: List,
                              capacity_ah: float = 2.0,
                              resistance: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        从多个放电循环提取OCV-SOC数据对
        
        Args:
            cycles: 循环数据列表 (需有voltage, current, time属性)
            capacity_ah: 电池容量
            resistance: 估计内阻
            
        Returns:
            (soc_all, ocv_all) 合并后的数据
        """
        soc_all = []
        ocv_all = []
        
        for cycle in cycles:
            if not hasattr(cycle, 'voltage') or len(cycle.voltage) < 10:
                continue
            
            # 处理循环
            processed = self.process_cycle(
                cycle.time, cycle.voltage, np.abs(cycle.current),
                getattr(cycle, 'temperature', None),
                capacity_ah=capacity_ah
            )
            
            if len(processed.soc) < 10:
                continue
            
            # 估算OCV
            soc, ocv = self.calculate_ocv_from_discharge(
                processed.voltage, processed.current, 
                processed.soc, resistance
            )
            
            soc_all.extend(soc)
            ocv_all.extend(ocv)
        
        return np.array(soc_all), np.array(ocv_all)
    
    def extract_capacity_trajectory(self, 
                                    cycles: List,
                                    nominal_capacity: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        提取容量衰减轨迹
        
        Args:
            cycles: 循环数据列表
            nominal_capacity: 标称容量
            
        Returns:
            (cycle_numbers, capacities, soh_values)
        """
        cycle_nums = []
        capacities = []
        
        for i, cycle in enumerate(cycles):
            if hasattr(cycle, 'capacity') and cycle.capacity is not None:
                cycle_nums.append(i)
                capacities.append(cycle.capacity)
        
        cycle_nums = np.array(cycle_nums)
        capacities = np.array(capacities)
        soh = capacities / nominal_capacity
        
        return cycle_nums, capacities, soh


def test_preprocessor():
    """测试预处理器"""
    # 生成测试数据
    np.random.seed(42)
    t = np.linspace(0, 3600, 1000)  # 1小时放电
    
    # 模拟放电曲线
    soc = 1 - t / 3600
    v_oc = 3.0 + 1.2 * soc  # 简单线性OCV
    i = 1.0 + 0.1 * np.random.randn(len(t))  # 1A恒流放电 + 噪声
    R = 0.1  # 内阻
    v = v_oc - i * R + 0.02 * np.random.randn(len(t))  # 端电压 + 噪声
    temp = 25 + 5 * (1 - np.exp(-t/600)) + 0.5 * np.random.randn(len(t))  # 温升
    
    # 添加一些异常值
    v[100] = np.nan
    v[200] = 10.0  # 超出范围
    
    # 处理数据
    preprocessor = DataPreprocessor()
    result = preprocessor.process_cycle(t, v, i, temp, capacity_ah=1.0)
    
    print("预处理结果:")
    print(f"  数据点数: {len(result.time)}")
    print(f"  持续时间: {result.duration:.0f} s")
    print(f"  容量: {result.capacity:.3f} Ah")
    print(f"  能量: {result.energy:.3f} Wh")
    print(f"  平均电压: {result.avg_voltage:.3f} V")
    print(f"  SOC范围: {result.soc.min():.3f} - {result.soc.max():.3f}")


if __name__ == "__main__":
    test_preprocessor()
