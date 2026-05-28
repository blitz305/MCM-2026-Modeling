"""
功耗模型参数估计器
==================
基于AndroWatts数据集估计各组件功耗模型参数

功耗模型结构:
- P_display = P_display_base + k_brightness * brightness
- P_cpu = sum_i(k_cpu_i * f_i^α)  (多核CPU功耗)
- P_network = P_wifi * u_wifi + P_cellular * u_cellular  (网络功耗)
- P_gps = P_gps_active * u_gps  (GPS功耗)
- P_background = P_gpu + P_memory + P_sensor  (后台任务)

总功耗:
P_total = P_display + P_cpu + P_network + P_gps + P_background
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy import stats
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# 支持相对和绝对导入
try:
    from .androwatts_loader import AndroWattsLoader, AndroWattsData
except ImportError:
    from data.androwatts_loader import AndroWattsLoader, AndroWattsData


@dataclass
class DisplayPowerParams:
    """屏幕功耗模型参数: P = P_base + k * brightness"""
    P_base: float       # 基础功耗 (mW)
    k_brightness: float # 亮度系数 (mW/%)
    r_squared: float    # 拟合优度


@dataclass
class CPUPowerParams:
    """CPU功耗模型参数: P = k * f^alpha"""
    k_big: float        # 大核系数
    k_mid: float        # 中核系数
    k_little: float     # 小核系数
    alpha: float        # 频率指数 (通常2-3)
    P_idle: float       # 空闲功耗 (mW)
    r_squared: float


@dataclass
class NetworkPowerParams:
    """网络功耗模型参数"""
    P_wifi_active: float    # WiFi活跃功耗 (mW)
    P_wifi_idle: float      # WiFi空闲功耗 (mW)
    P_cellular_active: float # 蜂窝活跃功耗 (mW)
    P_cellular_idle: float   # 蜂窝空闲功耗 (mW)
    P_bluetooth: float       # 蓝牙功耗 (mW)


@dataclass
class GPSPowerParams:
    """GPS功耗模型参数"""
    P_active: float     # 活跃功耗 (mW)
    P_idle: float       # 空闲功耗 (mW)


@dataclass
class BackgroundPowerParams:
    """后台任务功耗参数"""
    P_gpu_avg: float    # GPU平均功耗 (mW)
    P_memory_avg: float # 内存平均功耗 (mW)
    P_sensor_avg: float # 传感器平均功耗 (mW)
    P_system_idle: float # 系统空闲功耗 (mW)


@dataclass
class PowerModelParams:
    """完整功耗模型参数"""
    display: DisplayPowerParams
    cpu: CPUPowerParams
    network: NetworkPowerParams
    gps: GPSPowerParams
    background: BackgroundPowerParams
    
    # 总功耗统计
    total_mean: float
    total_std: float


class PowerModelEstimator:
    """功耗模型参数估计器"""
    
    def __init__(self, data: AndroWattsData):
        """
        初始化估计器
        
        Args:
            data: AndroWatts数据集
        """
        self.data = data
        self.params = None
        
    def estimate_display_params(self) -> DisplayPowerParams:
        """估计屏幕功耗参数"""
        brightness = self.data.get_brightness_array()
        display_power = self.data.get_component_array('display')
        
        # 线性回归: P = P_base + k * brightness
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            brightness, display_power
        )
        
        return DisplayPowerParams(
            P_base=max(0, intercept),  # 基础功耗不能为负
            k_brightness=slope,
            r_squared=r_value ** 2
        )
    
    def estimate_cpu_params(self) -> CPUPowerParams:
        """估计CPU功耗参数"""
        # 获取各核心功耗和频率
        cpu_big = self.data.get_component_array('cpu_big')
        cpu_mid = self.data.get_component_array('cpu_mid')
        cpu_little = self.data.get_component_array('cpu_little')
        
        freq_big = np.array([m.cpu_big_freq for m in self.data.measurements])
        freq_mid = np.array([m.cpu_mid_freq for m in self.data.measurements])
        freq_little = np.array([m.cpu_little_freq for m in self.data.measurements])
        
        # 功耗模型: P = k * f^alpha
        # 对大核进行非线性拟合来确定alpha
        
        # 过滤掉频率为0的数据点
        mask = freq_big > 0.1
        if np.sum(mask) < 10:
            # 如果数据不足，使用默认值
            alpha = 2.0
        else:
            # 对数线性拟合: log(P) = log(k) + alpha * log(f)
            log_freq = np.log(freq_big[mask])
            log_power = np.log(cpu_big[mask] + 1)  # +1避免log(0)
            
            try:
                slope, intercept, r_value, _, _ = stats.linregress(log_freq, log_power)
                alpha = max(1.0, min(3.5, slope))  # 限制在合理范围
            except:
                alpha = 2.0
        
        # 计算各核心的k系数
        def estimate_k(power, freq, alpha):
            """P = k * f^alpha => k = P / f^alpha"""
            mask = freq > 0.1
            if np.sum(mask) < 5:
                return np.mean(power) if len(power) > 0 else 1000
            return np.median(power[mask] / (freq[mask] ** alpha))
        
        k_big = estimate_k(cpu_big, freq_big, alpha)
        k_mid = estimate_k(cpu_mid, freq_mid, alpha)
        k_little = estimate_k(cpu_little, freq_little, alpha)
        
        # 空闲功耗估计 (低频时的功耗)
        total_cpu = cpu_big + cpu_mid + cpu_little
        idle_mask = (freq_big < 0.5) & (freq_mid < 0.5)
        P_idle = np.median(total_cpu[idle_mask]) if np.sum(idle_mask) > 0 else 500
        
        # 计算拟合优度
        predicted = (k_big * (freq_big ** alpha) + 
                     k_mid * (freq_mid ** alpha) + 
                     k_little * (freq_little ** alpha))
        actual = total_cpu
        
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        return CPUPowerParams(
            k_big=max(0, k_big),
            k_mid=max(0, k_mid),
            k_little=max(0, k_little),
            alpha=alpha,
            P_idle=max(0, P_idle),
            r_squared=max(0, r_squared)
        )
    
    def estimate_network_params(self) -> NetworkPowerParams:
        """估计网络功耗参数"""
        wifi_bt = self.data.get_component_array('wifi')
        cellular = self.data.get_component_array('cellular')
        
        # 使用统计数据
        # 注意: AndroWatts中WiFi和BT是合并的
        wifi_bt_mean = np.mean(wifi_bt)
        wifi_bt_std = np.std(wifi_bt)
        cellular_mean = np.mean(cellular)
        cellular_std = np.std(cellular)
        
        # 估计活跃和空闲状态功耗
        # 假设活跃状态是均值+1标准差，空闲是均值-1标准差
        return NetworkPowerParams(
            P_wifi_active=wifi_bt_mean + wifi_bt_std,
            P_wifi_idle=max(0, wifi_bt_mean - wifi_bt_std),
            P_cellular_active=cellular_mean + cellular_std,
            P_cellular_idle=max(0, cellular_mean * 0.1),  # 空闲时功耗很低
            P_bluetooth=wifi_bt_mean * 0.2  # 估计蓝牙占WiFi/BT组合的20%
        )
    
    def estimate_gps_params(self) -> GPSPowerParams:
        """估计GPS功耗参数"""
        gps = self.data.get_component_array('gps')
        
        # GPS的活跃/空闲状态
        gps_active_threshold = np.percentile(gps, 75)
        gps_active_mask = gps > gps_active_threshold
        
        P_active = np.mean(gps[gps_active_mask]) if np.sum(gps_active_mask) > 0 else np.max(gps)
        P_idle = np.min(gps) if len(gps) > 0 else 0
        
        return GPSPowerParams(
            P_active=max(0, P_active),
            P_idle=max(0, P_idle)
        )
    
    def estimate_background_params(self) -> BackgroundPowerParams:
        """估计后台功耗参数"""
        gpu = self.data.get_component_array('gpu')
        memory = self.data.get_component_array('memory')
        sensor = self.data.get_component_array('sensor')
        
        # 系统空闲功耗 = 最低总功耗时各组件的基础功耗之和
        total = self.data.get_component_array('total')
        idle_threshold = np.percentile(total, 10)
        idle_mask = total < idle_threshold
        
        if np.sum(idle_mask) > 0:
            P_system_idle = np.mean(total[idle_mask])
        else:
            P_system_idle = np.min(total)
        
        return BackgroundPowerParams(
            P_gpu_avg=np.mean(gpu),
            P_memory_avg=np.mean(memory),
            P_sensor_avg=np.mean(sensor),
            P_system_idle=P_system_idle
        )
    
    def estimate_all(self) -> PowerModelParams:
        """估计所有功耗模型参数"""
        total = self.data.get_component_array('total')
        
        self.params = PowerModelParams(
            display=self.estimate_display_params(),
            cpu=self.estimate_cpu_params(),
            network=self.estimate_network_params(),
            gps=self.estimate_gps_params(),
            background=self.estimate_background_params(),
            total_mean=np.mean(total),
            total_std=np.std(total)
        )
        
        return self.params
    
    def report(self) -> str:
        """生成参数估计报告"""
        if self.params is None:
            self.estimate_all()
        
        p = self.params
        
        lines = [
            "=" * 60,
            "Power Model Parameter Estimation Report",
            "=" * 60,
            "",
            "1. Display Power Model",
            "-" * 40,
            f"   P_display = {p.display.P_base:.1f} + {p.display.k_brightness:.2f} × brightness (mW)",
            f"   R² = {p.display.r_squared:.3f}",
            f"   At brightness=0:   P = {p.display.P_base:.1f} mW",
            f"   At brightness=100: P = {p.display.P_base + 100*p.display.k_brightness:.1f} mW",
            "",
            "2. CPU Power Model",
            "-" * 40,
            f"   P_cpu = k_big×f_big^α + k_mid×f_mid^α + k_little×f_little^α",
            f"   α (frequency exponent) = {p.cpu.alpha:.2f}",
            f"   k_big    = {p.cpu.k_big:.1f} mW/GHz^α",
            f"   k_mid    = {p.cpu.k_mid:.1f} mW/GHz^α",
            f"   k_little = {p.cpu.k_little:.1f} mW/GHz^α",
            f"   P_idle   = {p.cpu.P_idle:.1f} mW",
            f"   R² = {p.cpu.r_squared:.3f}",
            "",
            "3. Network Power Model",
            "-" * 40,
            f"   WiFi active:    {p.network.P_wifi_active:.1f} mW",
            f"   WiFi idle:      {p.network.P_wifi_idle:.1f} mW",
            f"   Cellular active:{p.network.P_cellular_active:.1f} mW",
            f"   Cellular idle:  {p.network.P_cellular_idle:.1f} mW",
            f"   Bluetooth:      {p.network.P_bluetooth:.1f} mW",
            "",
            "4. GPS Power Model",
            "-" * 40,
            f"   GPS active: {p.gps.P_active:.1f} mW",
            f"   GPS idle:   {p.gps.P_idle:.1f} mW",
            "",
            "5. Background Power",
            "-" * 40,
            f"   GPU avg:        {p.background.P_gpu_avg:.1f} mW",
            f"   Memory avg:     {p.background.P_memory_avg:.1f} mW",
            f"   Sensor avg:     {p.background.P_sensor_avg:.1f} mW",
            f"   System idle:    {p.background.P_system_idle:.1f} mW",
            "",
            "6. Total Power Statistics",
            "-" * 40,
            f"   Mean: {p.total_mean:.1f} mW",
            f"   Std:  {p.total_std:.1f} mW",
            "",
            "=" * 60,
        ]
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        if self.params is None:
            self.estimate_all()
        
        p = self.params
        return {
            'display': {
                'P_base_mW': p.display.P_base,
                'k_brightness': p.display.k_brightness,
                'r_squared': p.display.r_squared
            },
            'cpu': {
                'k_big': p.cpu.k_big,
                'k_mid': p.cpu.k_mid,
                'k_little': p.cpu.k_little,
                'alpha': p.cpu.alpha,
                'P_idle_mW': p.cpu.P_idle,
                'r_squared': p.cpu.r_squared
            },
            'network': {
                'wifi_active_mW': p.network.P_wifi_active,
                'wifi_idle_mW': p.network.P_wifi_idle,
                'cellular_active_mW': p.network.P_cellular_active,
                'cellular_idle_mW': p.network.P_cellular_idle,
                'bluetooth_mW': p.network.P_bluetooth
            },
            'gps': {
                'active_mW': p.gps.P_active,
                'idle_mW': p.gps.P_idle
            },
            'background': {
                'gpu_avg_mW': p.background.P_gpu_avg,
                'memory_avg_mW': p.background.P_memory_avg,
                'sensor_avg_mW': p.background.P_sensor_avg,
                'system_idle_mW': p.background.P_system_idle
            },
            'total': {
                'mean_mW': p.total_mean,
                'std_mW': p.total_std
            }
        }


def test_estimator():
    """测试功耗参数估计器"""
    # 加载数据
    data_dir = r"E:\MCM\AndroWatts（Zenodo，CC BY 4.0）"
    loader = AndroWattsLoader(data_dir)
    data = loader.load()
    
    # 估计参数
    estimator = PowerModelEstimator(data)
    params = estimator.estimate_all()
    
    # 打印报告
    print(estimator.report())
    
    return params


if __name__ == "__main__":
    test_estimator()
