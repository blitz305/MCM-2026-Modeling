"""
智能手机电池模型参数配置
==========================
包含所有模型参数的定义、典型值和物理意义说明

参数来源:
- NASA Battery Dataset
- CALCE Battery Research Group
- 学术文献和厂商规格书
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class BatteryParameters:
    """电池本体参数"""
    
    # 标称容量 (mAh)
    C_0: float = 4000.0  # 典型智能手机电池容量
    
    # 开路电压多项式系数 V_oc(SOC) = a0 + a1*SOC + a2*SOC^2 + a3*SOC^3
    # SOC 范围 [0, 1], V_oc 范围约 [3.0, 4.2] V
    V_oc_coeffs: np.ndarray = field(default_factory=lambda: np.array([
        3.0,    # a0: 最低电压基准
        1.5,    # a1: 一次项系数
        -0.8,   # a2: 二次项系数 (曲线弯曲)
        0.5     # a3: 三次项系数 (SOC高低端非线性)
    ]))
    
    # 参考内阻 (Ω) @ 25°C
    R_0: float = 0.10
    
    # 内阻温度系数 (Arrhenius)
    beta_R: float = 3000.0  # 激活能/R (K)
    
    # 参考温度 (K)
    T_ref: float = 298.15  # 25°C
    
    # 截止电压 (V)
    V_cutoff: float = 3.0
    
    # 最大电压 (V)
    V_max: float = 4.2
    
    def V_oc(self, soc: np.ndarray) -> np.ndarray:
        """计算开路电压 (V)
        
        Args:
            soc: 荷电状态 [0, 1]
        
        Returns:
            开路电压 (V)
        """
        soc = np.clip(soc, 0, 1)
        return (self.V_oc_coeffs[0] + 
                self.V_oc_coeffs[1] * soc + 
                self.V_oc_coeffs[2] * soc**2 + 
                self.V_oc_coeffs[3] * soc**3)
    
    def R(self, T: float) -> float:
        """计算温度依赖的内阻 (Ω)
        
        Arrhenius关系: R(T) = R_0 * exp(beta_R * (1/T - 1/T_ref))
        
        Args:
            T: 电池温度 (K)
        
        Returns:
            内阻 (Ω)
        """
        return self.R_0 * np.exp(self.beta_R * (1/T - 1/self.T_ref))


@dataclass
class TemperatureParameters:
    """温度影响参数"""
    
    # 参考温度 (K)
    T_ref: float = 298.15  # 25°C
    
    # 高温阈值 (K)
    T_high: float = 318.15  # 45°C
    
    # 低温容量衰减系数
    beta_T: float = 0.02  # 1/K
    
    # 高温容量衰减系数
    gamma_T: float = 0.005  # 1/K
    
    # 热容量 (J/K) - 用于温度动态模型
    m_cp: float = 30.0  # 典型手机电池热容
    
    # 散热系数 (W/K)
    h_A: float = 0.5  # 自然对流散热
    
    def capacity_factor(self, T: float) -> float:
        """计算温度对有效容量的修正因子
        
        Args:
            T: 电池温度 (K)
        
        Returns:
            容量修正因子 [0, 1]
        """
        if T < self.T_ref:
            # 低温: 容量下降 (Arrhenius修正)
            return np.exp(-self.beta_T * (self.T_ref - T))
        elif T <= self.T_high:
            # 常温: 容量正常
            return 1.0
        else:
            # 高温: 容量略微下降
            return max(0.5, 1.0 - self.gamma_T * (T - self.T_high))


@dataclass
class PowerParameters:
    """功耗模型参数
    
    数据来源: AndroWatts Dataset (Zenodo, CC BY 4.0)
    "Power Efficiency Unpacked: Modeling Per-Component Power Consumption in Mobile Devices"
    
    基于1000个测试样本的统计分析
    """
    
    # 基础待机功耗 (mW) - 系统空闲时最低功耗
    P_base: float = 500.0  # 从AndroWatts CPU空闲功耗估计
    
    # === 屏幕功耗 ===
    # 线性模型: P_display = P_screen_base + alpha_screen * brightness
    # R² = 0.386
    alpha_screen: float = 110.7  # 亮度每增加1%的功耗增量 (mW/%)
    P_screen_base: float = 3459.5  # 屏幕基础功耗 (mW) @ brightness=0
    # 亮度100%时: P_screen = 14528.1 mW
    
    # === CPU功耗 ===
    # 多核模型: P_cpu = k_big*f_big^α + k_mid*f_mid^α + k_little*f_little^α
    # α = 2.49 (频率指数)
    # 简化为负载模型: P_cpu = P_cpu_base + alpha_cpu_1*L + alpha_cpu_2*L^2
    alpha_cpu_1: float = 200.0   # CPU功耗一次项系数 (mW/%)
    alpha_cpu_2: float = 3.0     # CPU功耗二次项系数 (mW/%^2)
    P_cpu_base: float = 500.0    # CPU空闲功耗 (mW)
    # 满载时(L=100): P_cpu ≈ 500 + 200*100 + 3*10000 = 50500 mW
    
    # CPU频率-功耗模型系数 (高精度模型)
    cpu_k_big: float = 7083.6      # 大核系数 (mW/GHz^α)
    cpu_k_mid: float = 3104.7      # 中核系数 (mW/GHz^α)
    cpu_k_little: float = 7260.3   # 小核系数 (mW/GHz^α)
    cpu_alpha: float = 2.49        # 频率指数
    
    # === 网络功耗 (mW) ===
    # WiFi + Bluetooth 组合功耗
    P_wifi_active: float = 7539.1   # WiFi活跃状态
    P_wifi_idle: float = 5678.7     # WiFi空闲状态
    P_wifi: float = 6608.9          # WiFi平均功耗
    P_bluetooth: float = 1321.8     # 蓝牙估计功耗
    
    # 蜂窝网络功耗
    P_cellular_active: float = 212.5  # 蜂窝活跃
    P_cellular_idle: float = 17.8     # 蜂窝空闲
    P_4g: float = 178.3               # 4G平均功耗
    P_5g: float = 500.0               # 5G估计功耗 (无直接数据，基于文献)
    
    # === GPS功耗 (mW) ===
    P_gps_active: float = 17.2   # GPS活跃
    P_gps_idle: float = 10.7     # GPS空闲
    P_gps: float = 15.5          # GPS平均功耗
    
    # === 后台任务功耗 ===
    # GPU功耗
    P_gpu: float = 6009.4        # GPU平均功耗 (mW)
    
    # 后台功耗系数 (mW) - 基于GPU + Memory + Sensor
    alpha_bg: float = 7031.5     # 总后台功耗系数
    
    # === 传感器功耗 (mW) ===
    P_sensors: float = 375.7     # 传感器平均功耗
    
    # === 内存功耗 (mW) ===
    P_memory: float = 646.4      # 内存平均功耗


@dataclass  
class AgingParameters:
    """电池老化参数"""
    
    # 循环老化系数
    gamma_cycle: float = 0.0002  # 每循环容量衰减比例
    
    # 日历老化系数 (1/day)
    gamma_calendar: float = 0.00005
    
    # SEI膜生长系数 (平方根依赖)
    gamma_sei: float = 0.001
    
    # 初始健康状态
    SOH_0: float = 1.0
    
    def soh_degradation(self, n_cycles: float, days: float = 0) -> float:
        """计算电池健康状态
        
        采用半经验公式: SOH = 1 - gamma_sei*sqrt(n) - gamma_cycle*n - gamma_cal*days
        
        Args:
            n_cycles: 等效循环次数
            days: 使用天数 (日历老化)
        
        Returns:
            SOH [0, 1]
        """
        soh = (self.SOH_0 - 
               self.gamma_sei * np.sqrt(n_cycles) - 
               self.gamma_cycle * n_cycles -
               self.gamma_calendar * days)
        return max(0.0, min(1.0, soh))


@dataclass
class UsageScenario:
    """使用场景定义"""
    
    name: str = "default"
    
    # 屏幕亮度 [0, 100] %
    brightness: float = 50.0
    
    # 屏幕开启状态
    screen_on: bool = True
    
    # CPU负载 [0, 100] %
    cpu_load: float = 30.0
    
    # 网络模式: 0=飞行, 1=WiFi, 2=4G, 3=5G
    network_mode: int = 1
    
    # GPS开启状态
    gps_on: bool = False
    
    # 后台活动强度 [0, 1]
    background_activity: float = 0.2
    
    # 蓝牙开启状态
    bluetooth_on: bool = False
    
    # 传感器使用
    sensors_on: bool = True
    
    # 环境温度 (K)
    ambient_temp: float = 298.15  # 25°C


# 预定义使用场景
USAGE_SCENARIOS: Dict[str, UsageScenario] = {
    "idle": UsageScenario(
        name="待机模式",
        brightness=0.0,
        screen_on=False,
        cpu_load=5.0,
        network_mode=1,
        gps_on=False,
        background_activity=0.1,
        bluetooth_on=False,
        sensors_on=False
    ),
    "light": UsageScenario(
        name="轻度使用",
        brightness=30.0,
        screen_on=True,
        cpu_load=20.0,
        network_mode=1,
        gps_on=False,
        background_activity=0.2,
        bluetooth_on=False,
        sensors_on=True
    ),
    "moderate": UsageScenario(
        name="中度使用",
        brightness=50.0,
        screen_on=True,
        cpu_load=40.0,
        network_mode=2,
        gps_on=False,
        background_activity=0.3,
        bluetooth_on=True,
        sensors_on=True
    ),
    "heavy": UsageScenario(
        name="重度使用",
        brightness=80.0,
        screen_on=True,
        cpu_load=70.0,
        network_mode=3,
        gps_on=True,
        background_activity=0.5,
        bluetooth_on=True,
        sensors_on=True
    ),
    "gaming": UsageScenario(
        name="游戏模式",
        brightness=100.0,
        screen_on=True,
        cpu_load=95.0,
        network_mode=1,
        gps_on=False,
        background_activity=0.1,
        bluetooth_on=False,
        sensors_on=True
    ),
    "navigation": UsageScenario(
        name="导航模式",
        brightness=100.0,
        screen_on=True,
        cpu_load=50.0,
        network_mode=2,
        gps_on=True,
        background_activity=0.2,
        bluetooth_on=True,
        sensors_on=True
    ),
    "video_streaming": UsageScenario(
        name="视频播放",
        brightness=70.0,
        screen_on=True,
        cpu_load=30.0,
        network_mode=1,
        gps_on=False,
        background_activity=0.1,
        bluetooth_on=False,
        sensors_on=False
    ),
    "cold_outdoor": UsageScenario(
        name="寒冷户外",
        brightness=80.0,
        screen_on=True,
        cpu_load=40.0,
        network_mode=2,
        gps_on=True,
        background_activity=0.3,
        bluetooth_on=False,
        sensors_on=True,
        ambient_temp=268.15  # -5°C
    ),
    "hot_outdoor": UsageScenario(
        name="炎热户外",
        brightness=100.0,
        screen_on=True,
        cpu_load=40.0,
        network_mode=2,
        gps_on=True,
        background_activity=0.3,
        bluetooth_on=False,
        sensors_on=True,
        ambient_temp=313.15  # 40°C
    )
}


@dataclass
class ModelConfig:
    """模型配置"""
    
    battery: BatteryParameters = field(default_factory=BatteryParameters)
    temperature: TemperatureParameters = field(default_factory=TemperatureParameters)
    power: PowerParameters = field(default_factory=PowerParameters)
    aging: AgingParameters = field(default_factory=AgingParameters)
    
    # 仿真参数
    dt: float = 1.0  # 时间步长 (秒)
    t_max: float = 86400.0  # 最大仿真时间 (秒) = 24小时
    soc_initial: float = 1.0  # 初始SOC [0, 1]
    soc_cutoff: float = 0.0  # 截止SOC
    
    # 数值求解参数
    solver_method: str = "RK45"  # scipy.integrate.solve_ivp 方法
    rtol: float = 1e-6  # 相对误差容限
    atol: float = 1e-9  # 绝对误差容限


def get_default_config() -> ModelConfig:
    """获取默认模型配置"""
    return ModelConfig()


def print_parameters_summary(config: ModelConfig):
    """打印参数摘要"""
    print("=" * 60)
    print("电池模型参数摘要")
    print("=" * 60)
    
    print("\n【电池参数】")
    print(f"  标称容量: {config.battery.C_0} mAh")
    print(f"  参考内阻: {config.battery.R_0} Ω @ 25°C")
    print(f"  截止电压: {config.battery.V_cutoff} V")
    
    print("\n【功耗参数】")
    print(f"  基础待机: {config.power.P_base} mW")
    print(f"  屏幕系数: {config.power.alpha_screen} mW/%")
    print(f"  CPU一次项: {config.power.alpha_cpu_1} mW/%")
    print(f"  WiFi功耗: {config.power.P_wifi} mW")
    print(f"  4G功耗: {config.power.P_4g} mW")
    print(f"  5G功耗: {config.power.P_5g} mW")
    print(f"  GPS功耗: {config.power.P_gps} mW")
    
    print("\n【温度参数】")
    print(f"  参考温度: {config.temperature.T_ref - 273.15}°C")
    print(f"  低温系数: {config.temperature.beta_T} 1/K")
    
    print("\n【老化参数】")
    print(f"  循环衰减: {config.aging.gamma_cycle * 100}% /循环")
    print(f"  日历衰减: {config.aging.gamma_calendar * 100}% /天")
    
    print("=" * 60)


if __name__ == "__main__":
    config = get_default_config()
    print_parameters_summary(config)
