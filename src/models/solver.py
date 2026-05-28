"""
数值求解器模块
==============
使用scipy.integrate.solve_ivp求解电池SOC动态方程

支持功能:
- 自适应步长Runge-Kutta积分 (RK45)
- 事件检测 (SOC耗尽)
- 多场景切换
- 不确定性量化 (蒙特卡洛)
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Callable, List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.parameters import (
    ModelConfig,
    UsageScenario,
    USAGE_SCENARIOS,
    get_default_config
)
from models.battery_model import BatteryModel, BatteryState


@dataclass
class SimulationResult:
    """仿真结果数据类"""
    
    # 时间序列 (秒)
    time: np.ndarray
    
    # SOC序列 [0, 1]
    soc: np.ndarray
    
    # 电压序列 (V)
    voltage: np.ndarray
    
    # 电流序列 (mA)
    current: np.ndarray
    
    # 功耗序列 (mW)
    power: np.ndarray
    
    # 温度序列 (K) - 可选
    temperature: Optional[np.ndarray] = None
    
    # 剩余时间 (秒)
    time_to_empty: Optional[float] = None
    
    # 是否完全放电
    fully_discharged: bool = False
    
    # 场景名称
    scenario_name: str = ""
    
    # 初始SOC
    initial_soc: float = 1.0
    
    @property
    def time_hours(self) -> np.ndarray:
        """时间转换为小时"""
        return self.time / 3600.0
    
    @property
    def soc_percent(self) -> np.ndarray:
        """SOC转换为百分比"""
        return self.soc * 100.0
    
    @property
    def time_to_empty_hours(self) -> Optional[float]:
        """剩余时间转换为小时"""
        if self.time_to_empty is not None:
            return self.time_to_empty / 3600.0
        return None
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'time': self.time.tolist(),
            'soc': self.soc.tolist(),
            'voltage': self.voltage.tolist(),
            'current': self.current.tolist(),
            'power': self.power.tolist(),
            'temperature': self.temperature.tolist() if self.temperature is not None else None,
            'time_to_empty': self.time_to_empty,
            'fully_discharged': self.fully_discharged,
            'scenario_name': self.scenario_name,
            'initial_soc': self.initial_soc
        }


class BatterySolver:
    """电池模型数值求解器"""
    
    def __init__(self, model: Optional[BatteryModel] = None,
                 config: Optional[ModelConfig] = None):
        """初始化求解器
        
        Args:
            model: 电池模型实例
            config: 模型配置
        """
        self.config = config or get_default_config()
        self.model = model or BatteryModel(self.config)
    
    def create_scenario_function(
        self, 
        scenario: Union[UsageScenario, List[Tuple[float, UsageScenario]], 
                       Callable[[float], UsageScenario]]
    ) -> Callable[[float], UsageScenario]:
        """创建场景函数
        
        支持三种输入格式:
        1. 单一场景 (UsageScenario)
        2. 分段场景列表 [(t1, scenario1), (t2, scenario2), ...]
        3. 自定义函数
        
        Args:
            scenario: 场景定义
        
        Returns:
            时间到场景的映射函数
        """
        if isinstance(scenario, UsageScenario):
            # 单一场景
            return lambda t: scenario
        
        elif isinstance(scenario, list):
            # 分段场景
            def piecewise_scenario(t: float) -> UsageScenario:
                for i, (t_start, sc) in enumerate(scenario):
                    if i == len(scenario) - 1:
                        return sc
                    if t < scenario[i + 1][0]:
                        return sc
                return scenario[-1][1]
            return piecewise_scenario
        
        else:
            # 自定义函数
            return scenario
    
    def simulate(
        self,
        scenario: Union[UsageScenario, List[Tuple[float, UsageScenario]], 
                       Callable[[float], UsageScenario]],
        initial_soc: float = 1.0,
        soh: float = 1.0,
        t_max: Optional[float] = None,
        include_temperature: bool = False,
        initial_temp: Optional[float] = None,
        dense_output: bool = True,
        n_points: int = 1000
    ) -> SimulationResult:
        """运行仿真
        
        Args:
            scenario: 使用场景 (支持多种格式)
            initial_soc: 初始SOC [0, 1]
            soh: 电池健康状态 [0, 1]
            t_max: 最大仿真时间 (秒)，默认24小时
            include_temperature: 是否包含温度动态
            initial_temp: 初始温度 (K)
            dense_output: 是否输出密集点
            n_points: 输出点数
        
        Returns:
            仿真结果对象
        """
        t_max = t_max or self.config.t_max
        
        # 创建场景函数
        scenario_func = self.create_scenario_function(scenario)
        
        # 确定初始温度
        if initial_temp is None:
            initial_temp = scenario_func(0).ambient_temp
        
        # 设置初始条件
        if include_temperature:
            y0 = np.array([initial_soc, initial_temp])
        else:
            y0 = np.array([initial_soc])
        
        # 创建ODE函数
        ode_func = self.model.create_ode_function(
            scenario_func, soh, include_temperature
        )
        
        # 创建事件函数
        def soc_empty(t, y):
            return y[0] - self.config.soc_cutoff
        soc_empty.terminal = True
        soc_empty.direction = -1
        
        # 求解ODE
        sol = solve_ivp(
            ode_func,
            [0, t_max],
            y0,
            method=self.config.solver_method,
            events=soc_empty,
            dense_output=dense_output,
            rtol=self.config.rtol,
            atol=self.config.atol
        )
        
        # 检查是否完全放电
        fully_discharged = len(sol.t_events[0]) > 0
        if fully_discharged:
            time_to_empty = sol.t_events[0][0]
            t_end = time_to_empty
        else:
            time_to_empty = None
            t_end = t_max
        
        # 生成输出时间点
        if dense_output and sol.sol is not None:
            t_out = np.linspace(0, t_end, n_points)
            y_out = sol.sol(t_out)
        else:
            t_out = sol.t
            y_out = sol.y
        
        # 提取状态
        soc_out = np.clip(y_out[0], 0, 1)
        if include_temperature:
            temp_out = y_out[1]
        else:
            temp_out = np.array([scenario_func(t).ambient_temp for t in t_out])
        
        # 计算电压、电流、功耗
        voltage_out = np.zeros_like(t_out)
        current_out = np.zeros_like(t_out)
        power_out = np.zeros_like(t_out)
        
        for i, (t, soc, T) in enumerate(zip(t_out, soc_out, temp_out)):
            sc = scenario_func(t)
            power = self.model.power_model.total_power(sc)
            V = self.model.terminal_voltage(
                soc, 
                self.model.discharge_current(power, self.model.open_circuit_voltage(soc)),
                T
            )
            I = self.model.discharge_current(power, V)
            
            voltage_out[i] = V
            current_out[i] = I
            power_out[i] = power
        
        # 获取场景名称
        if isinstance(scenario, UsageScenario):
            scenario_name = scenario.name
        else:
            scenario_name = "混合场景"
        
        return SimulationResult(
            time=t_out,
            soc=soc_out,
            voltage=voltage_out,
            current=current_out,
            power=power_out,
            temperature=temp_out if include_temperature else None,
            time_to_empty=time_to_empty,
            fully_discharged=fully_discharged,
            scenario_name=scenario_name,
            initial_soc=initial_soc
        )
    
    def time_to_empty(
        self,
        scenario: Union[UsageScenario, Callable[[float], UsageScenario]],
        initial_soc: float = 1.0,
        soh: float = 1.0,
        T: Optional[float] = None
    ) -> float:
        """计算剩余时间
        
        Args:
            scenario: 使用场景
            initial_soc: 初始SOC [0, 1]
            soh: 电池健康状态 [0, 1]
            T: 电池温度 (K)
        
        Returns:
            剩余时间 (秒)，若未耗尽返回inf
        """
        result = self.simulate(
            scenario, 
            initial_soc=initial_soc, 
            soh=soh,
            t_max=self.config.t_max * 2,  # 延长时间确保放电完成
            dense_output=False
        )
        
        if result.time_to_empty is not None:
            return result.time_to_empty
        else:
            return float('inf')
    
    def compare_scenarios(
        self,
        scenarios: Dict[str, UsageScenario],
        initial_soc: float = 1.0,
        soh: float = 1.0
    ) -> Dict[str, SimulationResult]:
        """对比多个场景
        
        Args:
            scenarios: 场景字典
            initial_soc: 初始SOC
            soh: 健康状态
        
        Returns:
            各场景仿真结果
        """
        results = {}
        for name, scenario in scenarios.items():
            results[name] = self.simulate(
                scenario,
                initial_soc=initial_soc,
                soh=soh
            )
        return results


class MonteCarloSimulator:
    """蒙特卡洛不确定性量化"""
    
    def __init__(self, solver: BatterySolver):
        """初始化
        
        Args:
            solver: 电池求解器
        """
        self.solver = solver
    
    def sample_parameters(
        self,
        n_samples: int,
        param_ranges: Dict[str, Tuple[float, float]],
        distribution: str = 'uniform'
    ) -> List[Dict[str, float]]:
        """采样参数
        
        Args:
            n_samples: 采样数
            param_ranges: 参数范围字典 {'param_name': (min, max)}
            distribution: 分布类型 ('uniform', 'normal')
        
        Returns:
            参数样本列表
        """
        samples = []
        
        for _ in range(n_samples):
            sample = {}
            for param, (low, high) in param_ranges.items():
                if distribution == 'uniform':
                    sample[param] = np.random.uniform(low, high)
                elif distribution == 'normal':
                    mean = (low + high) / 2
                    std = (high - low) / 4  # 95%置信区间
                    sample[param] = np.clip(
                        np.random.normal(mean, std), low, high
                    )
            samples.append(sample)
        
        return samples
    
    def run_monte_carlo(
        self,
        scenario: UsageScenario,
        n_samples: int = 100,
        initial_soc: float = 1.0,
        soh_range: Tuple[float, float] = (0.95, 1.0),
        temp_range: Tuple[float, float] = (293.15, 303.15),
        power_scale_range: Tuple[float, float] = (0.9, 1.1)
    ) -> Dict:
        """运行蒙特卡洛仿真
        
        Args:
            scenario: 基准场景
            n_samples: 采样数
            initial_soc: 初始SOC
            soh_range: SOH范围
            temp_range: 温度范围 (K)
            power_scale_range: 功耗缩放范围
        
        Returns:
            统计结果
        """
        times_to_empty = []
        
        for i in range(n_samples):
            # 采样参数
            soh = np.random.uniform(*soh_range)
            temp = np.random.uniform(*temp_range)
            power_scale = np.random.uniform(*power_scale_range)
            
            # 修改场景
            modified_scenario = UsageScenario(
                name=scenario.name,
                brightness=scenario.brightness,
                screen_on=scenario.screen_on,
                cpu_load=scenario.cpu_load * power_scale,
                network_mode=scenario.network_mode,
                gps_on=scenario.gps_on,
                background_activity=scenario.background_activity * power_scale,
                bluetooth_on=scenario.bluetooth_on,
                sensors_on=scenario.sensors_on,
                ambient_temp=temp
            )
            
            # 仿真
            tte = self.solver.time_to_empty(
                modified_scenario,
                initial_soc=initial_soc,
                soh=soh
            )
            
            if tte != float('inf'):
                times_to_empty.append(tte)
        
        times_to_empty = np.array(times_to_empty)
        
        if len(times_to_empty) == 0:
            return {
                'mean': float('inf'),
                'std': 0,
                'median': float('inf'),
                'p5': float('inf'),
                'p95': float('inf'),
                'samples': [],
                'n_valid': 0
            }
        
        return {
            'mean': np.mean(times_to_empty),
            'std': np.std(times_to_empty),
            'median': np.median(times_to_empty),
            'p5': np.percentile(times_to_empty, 5),
            'p95': np.percentile(times_to_empty, 95),
            'samples': times_to_empty.tolist(),
            'n_valid': len(times_to_empty)
        }


def test_solver():
    """测试求解器"""
    print("=" * 60)
    print("电池求解器测试")
    print("=" * 60)
    
    # 创建求解器
    solver = BatterySolver()
    
    # 测试单一场景仿真
    print("\n【单一场景仿真测试 - 中度使用】")
    result = solver.simulate(
        USAGE_SCENARIOS['moderate'],
        initial_soc=1.0,
        soh=1.0
    )
    
    print(f"  仿真时间: {result.time[-1]/3600:.1f} 小时")
    print(f"  最终SOC: {result.soc[-1]*100:.1f}%")
    print(f"  完全放电: {result.fully_discharged}")
    if result.time_to_empty_hours:
        print(f"  续航时间: {result.time_to_empty_hours:.2f} 小时")
    
    # 测试多场景对比
    print("\n【多场景续航对比】")
    scenarios_to_test = {
        'idle': USAGE_SCENARIOS['idle'],
        'light': USAGE_SCENARIOS['light'],
        'moderate': USAGE_SCENARIOS['moderate'],
        'heavy': USAGE_SCENARIOS['heavy'],
    }
    
    results = solver.compare_scenarios(scenarios_to_test)
    
    for name, res in results.items():
        tte = res.time_to_empty_hours
        if tte:
            print(f"  {USAGE_SCENARIOS[name].name}: {tte:.1f} 小时")
        else:
            print(f"  {USAGE_SCENARIOS[name].name}: >24 小时")
    
    # 测试蒙特卡洛
    print("\n【蒙特卡洛不确定性量化 - 中度使用】")
    mc = MonteCarloSimulator(solver)
    mc_result = mc.run_monte_carlo(
        USAGE_SCENARIOS['moderate'],
        n_samples=50
    )
    
    print(f"  平均续航: {mc_result['mean']/3600:.2f} 小时")
    print(f"  标准差: {mc_result['std']/3600:.2f} 小时")
    print(f"  90%置信区间: [{mc_result['p5']/3600:.2f}, {mc_result['p95']/3600:.2f}] 小时")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    
    return result


if __name__ == "__main__":
    result = test_solver()
