"""
智能手机电池核心模型
=====================
实现等效电路模型(ECM)的核心方程

核心方程:
    dSOC/dt = -P_total(t) / (V(SOC,T) * C_eff(T,SOH) * 3600)

其中:
    - SOC: 荷电状态 [0, 1]
    - P_total: 总功耗 (mW)
    - V: 端电压 (V)
    - C_eff: 有效容量 (mAh)
"""

import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.parameters import (
    ModelConfig, 
    BatteryParameters, 
    TemperatureParameters,
    PowerParameters,
    AgingParameters,
    UsageScenario,
    get_default_config
)


@dataclass
class BatteryState:
    """电池状态数据类"""
    
    soc: float  # 荷电状态 [0, 1]
    voltage: float  # 端电压 (V)
    current: float  # 放电电流 (mA)
    power: float  # 总功耗 (mW)
    temperature: float  # 电池温度 (K)
    soh: float  # 健康状态 [0, 1]
    c_eff: float  # 有效容量 (mAh)
    resistance: float  # 内阻 (Ω)
    
    def to_dict(self) -> Dict[str, float]:
        """转换为字典"""
        return {
            'soc': self.soc,
            'voltage': self.voltage,
            'current': self.current,
            'power': self.power,
            'temperature': self.temperature,
            'soh': self.soh,
            'c_eff': self.c_eff,
            'resistance': self.resistance
        }


class PowerModel:
    """功耗模型
    
    计算各模块功耗并汇总
    """
    
    def __init__(self, params: PowerParameters):
        self.params = params
    
    def screen_power(self, brightness: float, screen_on: bool) -> float:
        """屏幕功耗 (mW)
        
        P_screen = P_base + alpha * brightness  (when screen_on)
        
        Args:
            brightness: 亮度 [0, 100] %
            screen_on: 屏幕是否开启
        
        Returns:
            功耗 (mW)
        """
        if not screen_on:
            return 0.0
        return self.params.P_screen_base + self.params.alpha_screen * brightness
    
    def cpu_power(self, load: float) -> float:
        """CPU功耗 (mW)
        
        非线性模型: P_cpu = P_base + alpha1*L + alpha2*L^2
        
        Args:
            load: CPU负载 [0, 100] %
        
        Returns:
            功耗 (mW)
        """
        return (self.params.P_cpu_base + 
                self.params.alpha_cpu_1 * load + 
                self.params.alpha_cpu_2 * load**2)
    
    def network_power(self, mode: int) -> float:
        """网络功耗 (mW)
        
        Args:
            mode: 网络模式 (0=飞行, 1=WiFi, 2=4G, 3=5G)
        
        Returns:
            功耗 (mW)
        """
        power_map = {
            0: 0.0,
            1: self.params.P_wifi,
            2: self.params.P_4g,
            3: self.params.P_5g
        }
        return power_map.get(mode, 0.0)
    
    def gps_power(self, gps_on: bool) -> float:
        """GPS功耗 (mW)"""
        return self.params.P_gps if gps_on else 0.0
    
    def background_power(self, activity: float) -> float:
        """后台应用功耗 (mW)
        
        Args:
            activity: 后台活动强度 [0, 1]
        
        Returns:
            功耗 (mW)
        """
        return self.params.alpha_bg * activity
    
    def bluetooth_power(self, bluetooth_on: bool) -> float:
        """蓝牙功耗 (mW)"""
        return self.params.P_bluetooth if bluetooth_on else 0.0
    
    def sensors_power(self, sensors_on: bool) -> float:
        """传感器功耗 (mW)"""
        return self.params.P_sensors if sensors_on else 0.0
    
    def total_power(self, scenario: UsageScenario) -> float:
        """计算总功耗 (mW)
        
        P_total = P_base + Σ P_i
        
        Args:
            scenario: 使用场景
        
        Returns:
            总功耗 (mW)
        """
        return (self.params.P_base +
                self.screen_power(scenario.brightness, scenario.screen_on) +
                self.cpu_power(scenario.cpu_load) +
                self.network_power(scenario.network_mode) +
                self.gps_power(scenario.gps_on) +
                self.background_power(scenario.background_activity) +
                self.bluetooth_power(scenario.bluetooth_on) +
                self.sensors_power(scenario.sensors_on))
    
    def power_breakdown(self, scenario: UsageScenario) -> Dict[str, float]:
        """功耗分解
        
        Returns:
            各模块功耗字典
        """
        return {
            'base': self.params.P_base,
            'screen': self.screen_power(scenario.brightness, scenario.screen_on),
            'cpu': self.cpu_power(scenario.cpu_load),
            'network': self.network_power(scenario.network_mode),
            'gps': self.gps_power(scenario.gps_on),
            'background': self.background_power(scenario.background_activity),
            'bluetooth': self.bluetooth_power(scenario.bluetooth_on),
            'sensors': self.sensors_power(scenario.sensors_on),
            'total': self.total_power(scenario)
        }


class TemperatureModel:
    """温度影响模型
    
    处理温度对电池性能的影响
    """
    
    def __init__(self, battery_params: BatteryParameters, 
                 temp_params: TemperatureParameters):
        self.battery = battery_params
        self.temp = temp_params
    
    def effective_capacity(self, T: float, soh: float) -> float:
        """计算有效容量 (mAh)
        
        C_eff = C_0 * SOH * f_T(T)
        
        Args:
            T: 电池温度 (K)
            soh: 健康状态 [0, 1]
        
        Returns:
            有效容量 (mAh)
        """
        f_T = self.temp.capacity_factor(T)
        return self.battery.C_0 * soh * f_T
    
    def resistance(self, T: float) -> float:
        """计算温度相关内阻 (Ω)
        
        Args:
            T: 电池温度 (K)
        
        Returns:
            内阻 (Ω)
        """
        return self.battery.R(T)
    
    def temperature_dynamics(self, T: float, T_amb: float, 
                            power_dissipated: float) -> float:
        """温度动态方程
        
        dT/dt = (Q_gen - Q_loss) / (m * c_p)
        
        Args:
            T: 当前电池温度 (K)
            T_amb: 环境温度 (K)
            power_dissipated: 电池内部耗散功率 (mW) = I^2 * R
        
        Returns:
            温度变化率 dT/dt (K/s)
        """
        # 发热功率 (mW -> W)
        Q_gen = power_dissipated / 1000.0
        
        # 散热功率 (W)
        Q_loss = self.temp.h_A * (T - T_amb)
        
        # 温度变化率
        dT_dt = (Q_gen - Q_loss) / self.temp.m_cp
        
        return dT_dt


class BatteryModel:
    """电池模型主类
    
    整合功耗模型、温度模型，实现核心SOC动态方程
    """
    
    def __init__(self, config: Optional[ModelConfig] = None):
        """初始化电池模型
        
        Args:
            config: 模型配置，若为None则使用默认配置
        """
        self.config = config or get_default_config()
        
        # 子模型
        self.power_model = PowerModel(self.config.power)
        self.temp_model = TemperatureModel(
            self.config.battery, 
            self.config.temperature
        )
        
        # 老化参数
        self.aging = self.config.aging
        
        # 累计放电量 (用于计算等效循环)
        self.cumulative_discharge = 0.0
    
    def open_circuit_voltage(self, soc: float) -> float:
        """计算开路电压 (V)
        
        Args:
            soc: 荷电状态 [0, 1]
        
        Returns:
            开路电压 (V)
        """
        return self.config.battery.V_oc(np.array([soc]))[0]
    
    def terminal_voltage(self, soc: float, current: float, T: float) -> float:
        """计算端电压 (V)
        
        V = V_oc(SOC) - I * R(T)
        
        Args:
            soc: 荷电状态 [0, 1]
            current: 放电电流 (mA)
            T: 电池温度 (K)
        
        Returns:
            端电压 (V)
        """
        V_oc = self.open_circuit_voltage(soc)
        R = self.temp_model.resistance(T)
        
        # 电流单位转换: mA -> A
        I_A = current / 1000.0
        
        V = V_oc - I_A * R
        
        # 限制电压范围
        V = np.clip(V, self.config.battery.V_cutoff, 
                   self.config.battery.V_max)
        
        return V
    
    def discharge_current(self, power: float, voltage: float) -> float:
        """计算放电电流 (mA)
        
        I = P / V
        
        Args:
            power: 功耗 (mW)
            voltage: 端电压 (V)
        
        Returns:
            放电电流 (mA)
        """
        if voltage <= 0:
            return 0.0
        return power / voltage
    
    def soc_derivative(self, soc: float, power: float, 
                       T: float, soh: float) -> float:
        """计算SOC变化率
        
        dSOC/dt = -I / (C_eff * 3600) = -P / (V * C_eff * 3600)
        
        注意: 
        - SOC 无量纲 [0, 1]
        - 时间单位: 秒
        - 需要迭代求解电压(因为V依赖于I，I依赖于V)
        
        Args:
            soc: 当前SOC [0, 1]
            power: 总功耗 (mW)
            T: 电池温度 (K)
            soh: 健康状态 [0, 1]
        
        Returns:
            dSOC/dt (1/s)
        """
        # 有效容量 (mAh)
        C_eff = self.temp_model.effective_capacity(T, soh)
        
        if C_eff <= 0:
            return 0.0
        
        # 迭代求解电压和电流 (简单迭代)
        # 初始估计: 使用开路电压
        V = self.open_circuit_voltage(soc)
        
        for _ in range(5):  # 最多迭代5次
            I = self.discharge_current(power, V)
            V_new = self.terminal_voltage(soc, I, T)
            if abs(V_new - V) < 0.001:  # 收敛判断
                break
            V = V_new
        
        I = self.discharge_current(power, V)
        
        # dSOC/dt = -I / (C_eff * 3600)
        # I 单位 mA, C_eff 单位 mAh
        # 3600 将小时转换为秒
        dSOC_dt = -I / (C_eff * 3600.0)
        
        return dSOC_dt
    
    def get_state(self, soc: float, scenario: UsageScenario, 
                  soh: float = 1.0) -> BatteryState:
        """获取当前电池状态
        
        Args:
            soc: 荷电状态 [0, 1]
            scenario: 使用场景
            soh: 健康状态 [0, 1]
        
        Returns:
            电池状态对象
        """
        T = scenario.ambient_temp
        power = self.power_model.total_power(scenario)
        C_eff = self.temp_model.effective_capacity(T, soh)
        R = self.temp_model.resistance(T)
        
        # 迭代求解电压和电流
        V = self.open_circuit_voltage(soc)
        for _ in range(5):
            I = self.discharge_current(power, V)
            V = self.terminal_voltage(soc, I, T)
        I = self.discharge_current(power, V)
        
        return BatteryState(
            soc=soc,
            voltage=V,
            current=I,
            power=power,
            temperature=T,
            soh=soh,
            c_eff=C_eff,
            resistance=R
        )
    
    def equivalent_cycles(self, delta_soc: float) -> float:
        """计算等效循环次数
        
        一次完整循环 = 100%放电 + 100%充电 = 200% SOC变化
        
        Args:
            delta_soc: SOC变化量 (绝对值)
        
        Returns:
            等效循环次数
        """
        return abs(delta_soc) / 2.0
    
    def create_ode_function(self, scenario_func: Callable[[float], UsageScenario],
                            soh: float = 1.0,
                            include_temperature: bool = False) -> Callable:
        """创建ODE右端函数
        
        用于scipy.integrate.solve_ivp
        
        Args:
            scenario_func: 时间到使用场景的映射函数
            soh: 健康状态 [0, 1]
            include_temperature: 是否包含温度动态
        
        Returns:
            ODE函数 f(t, y) -> dydt
        """
        
        def ode_func(t: float, y: np.ndarray) -> np.ndarray:
            """ODE右端函数
            
            状态向量:
            - y[0]: SOC
            - y[1]: T (如果include_temperature)
            """
            if include_temperature:
                soc = y[0]
                T = y[1]
            else:
                soc = y[0]
                scenario = scenario_func(t)
                T = scenario.ambient_temp
            
            # 限制SOC范围
            soc = np.clip(soc, 0, 1)
            
            # 获取当前场景
            scenario = scenario_func(t)
            
            # 计算功耗
            power = self.power_model.total_power(scenario)
            
            # SOC变化率
            dSOC_dt = self.soc_derivative(soc, power, T, soh)
            
            if include_temperature:
                # 计算电流
                V = self.open_circuit_voltage(soc)
                I = self.discharge_current(power, V)
                
                # 内阻发热
                R = self.temp_model.resistance(T)
                P_heat = (I/1000)**2 * R * 1000  # mW
                
                # 温度变化率
                dT_dt = self.temp_model.temperature_dynamics(
                    T, scenario.ambient_temp, P_heat
                )
                
                return np.array([dSOC_dt, dT_dt])
            else:
                return np.array([dSOC_dt])
        
        return ode_func
    
    def soc_empty_event(self, t: float, y: np.ndarray) -> float:
        """SOC=0 事件检测函数
        
        用于solve_ivp的events参数
        """
        return y[0] - self.config.soc_cutoff
    
    # 设置事件属性
    soc_empty_event.terminal = True
    soc_empty_event.direction = -1


def test_battery_model():
    """测试电池模型"""
    from config.parameters import USAGE_SCENARIOS
    
    print("=" * 60)
    print("电池模型测试")
    print("=" * 60)
    
    # 创建模型
    model = BatteryModel()
    
    # 测试不同场景下的功耗
    print("\n【各场景功耗测试】")
    for name, scenario in USAGE_SCENARIOS.items():
        power = model.power_model.total_power(scenario)
        print(f"  {scenario.name}: {power:.0f} mW")
    
    # 测试功耗分解
    print("\n【中度使用功耗分解】")
    breakdown = model.power_model.power_breakdown(USAGE_SCENARIOS['moderate'])
    for component, value in breakdown.items():
        print(f"  {component}: {value:.0f} mW")
    
    # 测试电池状态
    print("\n【电池状态测试 (SOC=80%, 中度使用)】")
    state = model.get_state(0.8, USAGE_SCENARIOS['moderate'])
    print(f"  SOC: {state.soc*100:.1f}%")
    print(f"  电压: {state.voltage:.2f} V")
    print(f"  电流: {state.current:.0f} mA")
    print(f"  功耗: {state.power:.0f} mW")
    print(f"  有效容量: {state.c_eff:.0f} mAh")
    
    # 测试SOC变化率
    print("\n【SOC变化率测试】")
    for soc in [1.0, 0.5, 0.2]:
        dSOC_dt = model.soc_derivative(
            soc, 
            model.power_model.total_power(USAGE_SCENARIOS['moderate']),
            298.15,  # 25°C
            1.0  # SOH=100%
        )
        hours_to_empty = -soc / dSOC_dt / 3600 if dSOC_dt != 0 else float('inf')
        print(f"  SOC={soc*100:.0f}%: dSOC/dt={dSOC_dt*3600*100:.2f}%/h, "
              f"预计剩余={hours_to_empty:.1f}h")
    
    print("\n" + "=" * 60)
    print("测试完成!")


if __name__ == "__main__":
    test_battery_model()
