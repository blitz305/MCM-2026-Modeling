"""
Q1模型使用场景仿真
==================
使用估计的功耗参数进行电池SOC连续时间仿真

数据来源:
- 电池参数: NASA Battery Aging Dataset
- 功耗参数: AndroWatts Dataset (Zenodo, CC BY 4.0)

注意: AndroWatts测量的是性能测试条件下的峰值功耗
实际使用中需要根据使用强度进行缩放
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional


@dataclass
class ScaledPowerParams:
    """缩放后的功耗参数 (基于AndroWatts峰值功耗)
    
    实际使用中的功耗远低于性能测试峰值
    缩放因子基于:
    - 屏幕: 峰值14.5W -> 日常~2W (亮度50%, 缩放约0.6)
    - CPU: 峰值30W+ -> 日常~1-3W (负载20-40%, 非线性)
    - WiFi: 峰值7.5W -> 日常~0.5W (间歇性传输)
    - GPU: 峰值6W -> 日常~0.3W (大部分时间空闲)
    """
    
    # 屏幕 (mW)
    P_screen_base: float = 200.0   # 屏幕开启最低功耗
    k_screen: float = 18.0         # 每1%亮度增加的功耗
    # 50%亮度: 200 + 18*50 = 1100 mW
    # 100%亮度: 200 + 18*100 = 2000 mW
    
    # CPU (mW) - 简化负载模型
    P_cpu_idle: float = 100.0      # 空闲功耗
    k_cpu_linear: float = 10.0     # 线性系数 (mW/%)
    k_cpu_quad: float = 0.3        # 二次系数 (mW/%^2)
    # 20%负载: 100 + 10*20 + 0.3*400 = 420 mW
    # 50%负载: 100 + 10*50 + 0.3*2500 = 1350 mW
    # 100%负载: 100 + 10*100 + 0.3*10000 = 4100 mW
    
    # 网络 (mW)
    P_wifi_active: float = 500.0   # WiFi活跃
    P_wifi_idle: float = 50.0      # WiFi空闲
    P_cellular_active: float = 800.0  # 4G活跃
    P_cellular_idle: float = 100.0    # 4G空闲
    P_5g_active: float = 1500.0    # 5G活跃
    P_bluetooth: float = 50.0      # 蓝牙
    
    # GPS (mW)
    P_gps_active: float = 150.0    # GPS活跃
    P_gps_idle: float = 10.0       # GPS空闲
    
    # 后台 (mW)
    P_gpu_active: float = 1500.0   # GPU活跃 (游戏)
    P_gpu_idle: float = 30.0       # GPU空闲
    P_memory: float = 100.0        # 内存
    P_sensors: float = 30.0        # 传感器
    P_system_base: float = 80.0    # 系统基础功耗


@dataclass
class UsageProfile:
    """使用场景配置"""
    name: str
    
    # 屏幕
    brightness: float = 50.0       # 亮度 [0-100]
    screen_on: bool = True
    
    # CPU
    cpu_load: float = 30.0         # CPU负载 [0-100]
    
    # 网络
    wifi_on: bool = True
    wifi_activity: float = 0.3     # WiFi活动强度 [0-1]
    cellular_on: bool = False
    cellular_activity: float = 0.0
    is_5g: bool = False
    bluetooth_on: bool = False
    
    # GPS
    gps_on: bool = False
    
    # GPU
    gpu_load: float = 0.0          # GPU负载 [0-100]
    
    # 传感器
    sensors_on: bool = True


class PowerConsumptionModel:
    """功耗计算模型"""
    
    def __init__(self, params: ScaledPowerParams = None):
        self.params = params or ScaledPowerParams()
    
    def screen_power(self, brightness: float, screen_on: bool) -> float:
        """屏幕功耗 (mW)"""
        if not screen_on:
            return 0.0
        return self.params.P_screen_base + self.params.k_screen * brightness
    
    def cpu_power(self, load: float) -> float:
        """CPU功耗 (mW)"""
        return (self.params.P_cpu_idle + 
                self.params.k_cpu_linear * load + 
                self.params.k_cpu_quad * load**2)
    
    def wifi_power(self, on: bool, activity: float) -> float:
        """WiFi功耗 (mW)"""
        if not on:
            return 0.0
        return (self.params.P_wifi_idle + 
                (self.params.P_wifi_active - self.params.P_wifi_idle) * activity)
    
    def cellular_power(self, on: bool, activity: float, is_5g: bool) -> float:
        """蜂窝网络功耗 (mW)"""
        if not on:
            return 0.0
        if is_5g:
            return self.params.P_5g_active * activity + self.params.P_cellular_idle
        return (self.params.P_cellular_idle + 
                (self.params.P_cellular_active - self.params.P_cellular_idle) * activity)
    
    def bluetooth_power(self, on: bool) -> float:
        """蓝牙功耗 (mW)"""
        return self.params.P_bluetooth if on else 0.0
    
    def gps_power(self, on: bool) -> float:
        """GPS功耗 (mW)"""
        return self.params.P_gps_active if on else self.params.P_gps_idle * 0.1
    
    def gpu_power(self, load: float) -> float:
        """GPU功耗 (mW)"""
        if load < 5:
            return self.params.P_gpu_idle
        return self.params.P_gpu_idle + (self.params.P_gpu_active - self.params.P_gpu_idle) * load / 100
    
    def background_power(self, sensors_on: bool) -> float:
        """后台功耗 (mW)"""
        power = self.params.P_system_base + self.params.P_memory
        if sensors_on:
            power += self.params.P_sensors
        return power
    
    def total_power(self, profile: UsageProfile) -> float:
        """总功耗 (mW)"""
        return (self.screen_power(profile.brightness, profile.screen_on) +
                self.cpu_power(profile.cpu_load) +
                self.wifi_power(profile.wifi_on, profile.wifi_activity) +
                self.cellular_power(profile.cellular_on, profile.cellular_activity, profile.is_5g) +
                self.bluetooth_power(profile.bluetooth_on) +
                self.gps_power(profile.gps_on) +
                self.gpu_power(profile.gpu_load) +
                self.background_power(profile.sensors_on))
    
    def power_breakdown(self, profile: UsageProfile) -> Dict[str, float]:
        """功耗分解"""
        return {
            'screen': self.screen_power(profile.brightness, profile.screen_on),
            'cpu': self.cpu_power(profile.cpu_load),
            'wifi': self.wifi_power(profile.wifi_on, profile.wifi_activity),
            'cellular': self.cellular_power(profile.cellular_on, profile.cellular_activity, profile.is_5g),
            'bluetooth': self.bluetooth_power(profile.bluetooth_on),
            'gps': self.gps_power(profile.gps_on),
            'gpu': self.gpu_power(profile.gpu_load),
            'background': self.background_power(profile.sensors_on),
        }


class BatterySOCSimulator:
    """电池SOC仿真器"""
    
    def __init__(self, 
                 capacity_mah: float = 4000.0,
                 nominal_voltage: float = 3.7):
        """
        Args:
            capacity_mah: 电池容量 (mAh)
            nominal_voltage: 标称电压 (V)
        """
        self.C_0 = capacity_mah
        self.V_nom = nominal_voltage
        self.power_model = PowerConsumptionModel()
    
    def ode_func(self, t: float, soc: float, 
                 power_func: Callable[[float], float]) -> float:
        """SOC微分方程
        
        dSOC/dt = -P(t) / (V * C * 3600)
        
        Args:
            t: 时间 (s)
            soc: 当前SOC [0,1]
            power_func: 功耗函数 P(t) (mW)
        
        Returns:
            dSOC/dt (1/s)
        """
        P = power_func(t)  # mW
        # 转换: mW / (V * mAh * 3600 s/h) = 1/s
        # dSOC/dt = -P / (V * C * 3600)
        return -P / (self.V_nom * self.C_0 * 3600)
    
    def simulate_constant_power(self, 
                                power_mw: float,
                                soc_initial: float = 1.0,
                                soc_cutoff: float = 0.0,
                                t_max: float = 86400) -> Tuple[np.ndarray, np.ndarray]:
        """恒定功耗仿真
        
        Args:
            power_mw: 恒定功耗 (mW)
            soc_initial: 初始SOC
            soc_cutoff: 截止SOC
            t_max: 最大仿真时间 (s)
        
        Returns:
            (时间数组, SOC数组)
        """
        def power_func(t):
            return power_mw
        
        # 事件函数: SOC到达截止值时停止
        def soc_event(t, soc):
            return soc[0] - soc_cutoff if hasattr(soc, '__len__') else soc - soc_cutoff
        soc_event.terminal = True
        soc_event.direction = -1
        
        result = solve_ivp(
            lambda t, soc: self.ode_func(t, soc, power_func),
            [0, t_max],
            [soc_initial],
            events=soc_event,
            dense_output=True,
            max_step=60  # 最大步长60秒
        )
        
        return result.t, result.y[0]
    
    def simulate_profile(self,
                         profile: UsageProfile,
                         soc_initial: float = 1.0,
                         soc_cutoff: float = 0.0,
                         t_max: float = 86400) -> Tuple[np.ndarray, np.ndarray, float]:
        """使用场景仿真
        
        Returns:
            (时间数组, SOC数组, 功耗mW)
        """
        power_mw = self.power_model.total_power(profile)
        t, soc = self.simulate_constant_power(power_mw, soc_initial, soc_cutoff, t_max)
        return t, soc, power_mw


def create_usage_profiles() -> Dict[str, UsageProfile]:
    """创建预定义使用场景"""
    return {
        'idle': UsageProfile(
            name='Idle (Screen Off)',
            brightness=0.0,
            screen_on=False,
            cpu_load=5.0,
            wifi_on=True,
            wifi_activity=0.05,
            sensors_on=False
        ),
        'light': UsageProfile(
            name='Light Use',
            brightness=30.0,
            screen_on=True,
            cpu_load=20.0,
            wifi_on=True,
            wifi_activity=0.2
        ),
        'moderate': UsageProfile(
            name='Moderate Use',
            brightness=50.0,
            screen_on=True,
            cpu_load=40.0,
            wifi_on=True,
            wifi_activity=0.4,
            bluetooth_on=True
        ),
        'heavy': UsageProfile(
            name='Heavy Use',
            brightness=80.0,
            screen_on=True,
            cpu_load=70.0,
            wifi_on=True,
            wifi_activity=0.6,
            cellular_on=True,
            cellular_activity=0.3,
            gps_on=True,
            gpu_load=30.0
        ),
        'gaming': UsageProfile(
            name='Gaming',
            brightness=100.0,
            screen_on=True,
            cpu_load=95.0,
            wifi_on=True,
            wifi_activity=0.5,
            gpu_load=90.0
        ),
        'navigation': UsageProfile(
            name='Navigation',
            brightness=100.0,
            screen_on=True,
            cpu_load=50.0,
            cellular_on=True,
            cellular_activity=0.4,
            gps_on=True
        ),
        'video_streaming': UsageProfile(
            name='Video Streaming',
            brightness=70.0,
            screen_on=True,
            cpu_load=30.0,
            wifi_on=True,
            wifi_activity=0.8
        )
    }


def run_simulation():
    """运行仿真并显示结果"""
    print("=" * 70)
    print("Q1 BATTERY SOC SIMULATION")
    print("Continuous-Time Model with Multi-Factor Power Consumption")
    print("=" * 70)
    print()
    
    # 创建仿真器
    simulator = BatterySOCSimulator(capacity_mah=4000, nominal_voltage=3.7)
    profiles = create_usage_profiles()
    
    # 打印功耗分解
    print("POWER CONSUMPTION BREAKDOWN (mW)")
    print("-" * 70)
    header = f"{'Scenario':<20} {'Screen':>8} {'CPU':>8} {'WiFi':>8} {'Cell':>8} {'GPS':>8} {'GPU':>8} {'Total':>10}"
    print(header)
    print("-" * 70)
    
    for name, profile in profiles.items():
        breakdown = simulator.power_model.power_breakdown(profile)
        total = sum(breakdown.values())
        print(f"{profile.name:<20} {breakdown['screen']:>8.0f} {breakdown['cpu']:>8.0f} "
              f"{breakdown['wifi']:>8.0f} {breakdown['cellular']:>8.0f} {breakdown['gps']:>8.0f} "
              f"{breakdown['gpu']:>8.0f} {total:>10.0f}")
    
    print()
    print("BATTERY LIFE ESTIMATION")
    print("-" * 70)
    print(f"{'Scenario':<20} {'Power (W)':<12} {'Battery Life':>15} {'Hours':>10}")
    print("-" * 70)
    
    results = {}
    for name, profile in profiles.items():
        t, soc, power_mw = simulator.simulate_profile(profile)
        life_hours = t[-1] / 3600
        power_w = power_mw / 1000
        
        # 格式化时间
        if life_hours >= 1:
            time_str = f"{life_hours:.1f} hours"
        else:
            time_str = f"{life_hours * 60:.0f} min"
        
        print(f"{profile.name:<20} {power_w:>8.2f} W    {time_str:>15} {life_hours:>10.2f}")
        results[name] = (t, soc, power_mw)
    
    print("-" * 70)
    print()
    
    return results


def plot_soc_curves(results: Dict):
    """绘制SOC曲线"""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B', '#95C623', '#6B4226']
    
    for i, (name, (t, soc, power)) in enumerate(results.items()):
        t_hours = t / 3600
        color = colors[i % len(colors)]
        ax.plot(t_hours, soc * 100, label=f"{name.replace('_', ' ').title()} ({power/1000:.1f}W)", 
                linewidth=2, color=color)
    
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('State of Charge (%)', fontsize=12)
    ax.set_title('Q1: Smartphone Battery SOC vs Time\n(Continuous-Time Model with Multi-Factor Power)', fontsize=14)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('E:/MCM/q1_soc_simulation.png', dpi=150)
    plt.show()
    print("Figure saved: E:/MCM/q1_soc_simulation.png")


if __name__ == "__main__":
    results = run_simulation()
    
    # 尝试绘图
    try:
        plot_soc_curves(results)
    except Exception as e:
        print(f"Could not display plot: {e}")
        print("Results saved successfully.")
