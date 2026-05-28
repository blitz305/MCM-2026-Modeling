"""
Q2: Time-to-Empty预测与不确定性量化
====================================
基于Monte Carlo采样 + Sobol全局敏感性分析

核心功能:
1. 多源不确定性建模（电池参数、功耗参数、用户行为、环境）
2. Monte Carlo采样获取TTE概率分布
3. Sobol敏感性分析量化各因素贡献
4. 不确定性分解与可视化

数据来源:
- 电池参数: NASA Battery Aging Dataset
- 功耗参数: AndroWatts Dataset (Zenodo, CC BY 4.0)
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

import numpy as np
from scipy.integrate import solve_ivp
from scipy import stats
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable, Optional
import warnings
warnings.filterwarnings('ignore')

# 尝试导入SALib（如果不存在则使用简化版）
try:
    from SALib.sample import saltelli
    from SALib.analyze import sobol
    HAS_SALIB = True
except ImportError:
    HAS_SALIB = False
    print("Warning: SALib not installed. Using simplified sensitivity analysis.")
    print("Install with: pip install SALib")


# ============================================================================
# 参数不确定性定义
# ============================================================================

@dataclass
class UncertaintySpec:
    """参数不确定性规格"""
    name: str           # 参数名称
    mean: float         # 均值
    std: float          # 标准差
    dist: str = 'normal'  # 分布类型: 'normal', 'uniform', 'lognormal'
    bounds: Tuple[float, float] = None  # 边界 (用于uniform或截断)
    category: str = 'other'  # 分类: 'battery', 'power', 'behavior', 'environment'


# 定义所有不确定参数
UNCERTAINTY_PARAMS = {
    # === 电池参数 ===
    'C_0': UncertaintySpec(
        name='Battery Capacity', mean=4000.0, std=200.0,
        bounds=(3500, 4500), category='battery'
    ),
    'R_0': UncertaintySpec(
        name='Internal Resistance', mean=0.045, std=0.010,
        bounds=(0.030, 0.080), category='battery'
    ),
    'SOH': UncertaintySpec(
        name='State of Health', mean=0.95, std=0.05,
        bounds=(0.80, 1.00), category='battery'
    ),
    
    # === 功耗参数 ===
    'k_screen': UncertaintySpec(
        name='Screen Power Coeff', mean=18.0, std=3.0,
        bounds=(12.0, 25.0), category='power'
    ),
    'k_cpu_linear': UncertaintySpec(
        name='CPU Linear Coeff', mean=10.0, std=2.0,
        bounds=(6.0, 15.0), category='power'
    ),
    'k_cpu_quad': UncertaintySpec(
        name='CPU Quadratic Coeff', mean=0.3, std=0.05,
        bounds=(0.15, 0.45), category='power'
    ),
    'P_wifi': UncertaintySpec(
        name='WiFi Power', mean=230.0, std=50.0,
        bounds=(150.0, 350.0), category='power'
    ),
    
    # === 用户行为 ===
    'brightness': UncertaintySpec(
        name='Screen Brightness', mean=50.0, std=15.0,
        bounds=(20.0, 100.0), category='behavior'
    ),
    'cpu_load': UncertaintySpec(
        name='CPU Load', mean=40.0, std=15.0,
        bounds=(10.0, 90.0), category='behavior'
    ),
    'wifi_activity': UncertaintySpec(
        name='WiFi Activity', mean=0.4, std=0.15,
        bounds=(0.1, 0.9), category='behavior'
    ),
    
    # === 环境 ===
    # 温度固定为25°C（与假设1一致），不参与Monte Carlo采样
    # 'temperature': UncertaintySpec(
    #     name='Ambient Temperature', mean=298.15, std=5.0,
    #     bounds=(273.15, 318.15), category='environment'
    # ),
}


# ============================================================================
# 电池模型（简化版，用于Monte Carlo高效计算）
# ============================================================================

class SimplifiedBatteryModel:
    """简化电池模型（用于Monte Carlo仿真）"""
    
    def __init__(self, params: Dict[str, float] = None):
        """
        Args:
            params: 参数字典，覆盖默认值
        """
        # 默认参数
        self.C_0 = 4000.0        # mAh
        self.V_nom = 3.7         # V (标称电压，简化计算)
        self.R_0 = 0.045         # Ohm
        self.SOH = 1.0           # [0,1]
        self.T_ref = 298.15      # K
        self.beta_T = 0.02       # 温度系数
        
        # 功耗参数（缩放后）
        self.P_screen_base = 200.0   # mW
        self.k_screen = 18.0         # mW/%
        self.P_cpu_idle = 100.0      # mW
        self.k_cpu_linear = 10.0     # mW/%
        self.k_cpu_quad = 0.3        # mW/%^2
        self.P_wifi_active = 230.0   # mW
        self.P_wifi_idle = 30.0      # mW
        self.P_base = 200.0          # mW (系统基础)
        
        # 使用场景参数
        self.brightness = 50.0       # %
        self.cpu_load = 40.0         # %
        self.wifi_activity = 0.4     # [0,1]
        self.temperature = 298.15    # K
        
        # 覆盖参数
        if params:
            for key, value in params.items():
                if hasattr(self, key):
                    setattr(self, key, value)
    
    def temperature_factor(self, T: float) -> float:
        """温度对容量的修正因子"""
        if T < self.T_ref:
            return np.exp(-self.beta_T * (self.T_ref - T))
        elif T <= 318.15:  # 45°C
            return 1.0
        else:
            return max(0.5, 1.0 - 0.005 * (T - 318.15))
    
    def effective_capacity(self) -> float:
        """有效容量 (mAh)"""
        f_T = self.temperature_factor(self.temperature)
        return self.C_0 * self.SOH * f_T
    
    def total_power(self) -> float:
        """总功耗 (mW)"""
        # 屏幕功耗
        P_screen = self.P_screen_base + self.k_screen * self.brightness
        
        # CPU功耗
        P_cpu = (self.P_cpu_idle + 
                 self.k_cpu_linear * self.cpu_load + 
                 self.k_cpu_quad * self.cpu_load**2)
        
        # WiFi功耗
        P_wifi = (self.P_wifi_idle + 
                  (self.P_wifi_active - self.P_wifi_idle) * self.wifi_activity)
        
        # 总功耗
        return P_screen + P_cpu + P_wifi + self.P_base
    
    def time_to_empty(self, soc_initial: float = 1.0, soc_cutoff: float = 0.0) -> float:
        """计算Time-to-Empty (秒)
        
        简化模型：假设恒定功耗（对于单场景合理）
        TTE = (SOC_initial - SOC_cutoff) * C_eff * V / P
        
        Args:
            soc_initial: 初始SOC [0,1]
            soc_cutoff: 截止SOC
        
        Returns:
            Time-to-Empty (秒)
        """
        C_eff = self.effective_capacity()  # mAh
        P_total = self.total_power()       # mW
        
        if P_total <= 0:
            return float('inf')
        
        # 能量计算
        # E = (SOC_init - SOC_cut) * C_eff * V (mWh)
        # TTE = E / P (h) -> 转换为秒
        delta_soc = soc_initial - soc_cutoff
        E_available = delta_soc * C_eff * self.V_nom  # mWh
        TTE_hours = E_available / P_total
        TTE_seconds = TTE_hours * 3600
        
        return TTE_seconds
    
    def simulate_soc(self, t_max: float = 86400, n_points: int = 500,
                     soc_initial: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """仿真SOC曲线
        
        Args:
            t_max: 最大仿真时间 (秒)
            n_points: 输出点数
            soc_initial: 初始SOC
        
        Returns:
            (time_array, soc_array)
        """
        C_eff = self.effective_capacity()
        P_total = self.total_power()
        
        # dSOC/dt = -P / (V * C * 3600)
        dSOC_dt = -P_total / (self.V_nom * C_eff * 3600)
        
        # 计算TTE
        tte = -soc_initial / dSOC_dt if dSOC_dt < 0 else float('inf')
        t_end = min(t_max, tte)
        
        # 生成时间点
        t = np.linspace(0, t_end, n_points)
        soc = soc_initial + dSOC_dt * t
        soc = np.clip(soc, 0, 1)
        
        return t, soc


# ============================================================================
# Monte Carlo 采样器
# ============================================================================

class MonteCarloSampler:
    """Monte Carlo参数采样器"""
    
    def __init__(self, param_specs: Dict[str, UncertaintySpec]):
        self.param_specs = param_specs
        self.param_names = list(param_specs.keys())
        self.n_params = len(self.param_names)
    
    def sample_random(self, n_samples: int, seed: int = None) -> np.ndarray:
        """随机采样
        
        Args:
            n_samples: 采样数
            seed: 随机种子
        
        Returns:
            samples: shape (n_samples, n_params)
        """
        if seed is not None:
            np.random.seed(seed)
        
        samples = np.zeros((n_samples, self.n_params))
        
        for i, name in enumerate(self.param_names):
            spec = self.param_specs[name]
            
            if spec.dist == 'uniform' and spec.bounds:
                samples[:, i] = np.random.uniform(
                    spec.bounds[0], spec.bounds[1], n_samples
                )
            elif spec.dist == 'lognormal':
                # 对数正态分布
                sigma = np.sqrt(np.log(1 + (spec.std / spec.mean)**2))
                mu = np.log(spec.mean) - 0.5 * sigma**2
                samples[:, i] = np.random.lognormal(mu, sigma, n_samples)
            else:
                # 截断正态分布
                if spec.bounds:
                    low, high = spec.bounds
                    a = (low - spec.mean) / spec.std
                    b = (high - spec.mean) / spec.std
                    samples[:, i] = stats.truncnorm.rvs(
                        a, b, loc=spec.mean, scale=spec.std, size=n_samples
                    )
                else:
                    samples[:, i] = np.random.normal(
                        spec.mean, spec.std, n_samples
                    )
        
        return samples
    
    def sample_saltelli(self, n_base: int = 256) -> np.ndarray:
        """Saltelli采样（用于Sobol分析）
        
        Args:
            n_base: 基础采样数（总样本数约为 n_base * (2*n_params + 2)）
        
        Returns:
            samples: Saltelli采样矩阵
        """
        if not HAS_SALIB:
            print("SALib not available, using random sampling instead")
            return self.sample_random(n_base * (2 * self.n_params + 2))
        
        # 定义问题
        problem = {
            'num_vars': self.n_params,
            'names': self.param_names,
            'bounds': []
        }
        
        for name in self.param_names:
            spec = self.param_specs[name]
            if spec.bounds:
                problem['bounds'].append(list(spec.bounds))
            else:
                # 使用3-sigma范围
                low = spec.mean - 3 * spec.std
                high = spec.mean + 3 * spec.std
                problem['bounds'].append([low, high])
        
        # Saltelli采样
        samples = saltelli.sample(problem, n_base, calc_second_order=False)
        
        return samples
    
    def samples_to_params(self, samples: np.ndarray) -> List[Dict[str, float]]:
        """将采样矩阵转换为参数字典列表"""
        params_list = []
        for i in range(samples.shape[0]):
            params = {name: samples[i, j] 
                      for j, name in enumerate(self.param_names)}
            params_list.append(params)
        return params_list


# ============================================================================
# Monte Carlo 仿真引擎
# ============================================================================

class MonteCarloSimulator:
    """Monte Carlo仿真引擎"""
    
    def __init__(self, sampler: MonteCarloSampler):
        self.sampler = sampler
        self.results = None
    
    def run_simulation(self, samples: np.ndarray, 
                       soc_initial: float = 1.0,
                       scenario_name: str = "custom",
                       verbose: bool = True) -> Dict:
        """运行Monte Carlo仿真
        
        Args:
            samples: 参数采样矩阵 (n_samples, n_params)
            soc_initial: 初始SOC
            scenario_name: 场景名称
            verbose: 是否打印进度
        
        Returns:
            结果字典
        """
        n_samples = samples.shape[0]
        tte_samples = np.zeros(n_samples)
        power_samples = np.zeros(n_samples)
        
        if verbose:
            print(f"Running Monte Carlo simulation ({n_samples} samples)...")
        
        for i in range(n_samples):
            # 构建参数字典
            params = {name: samples[i, j] 
                      for j, name in enumerate(self.sampler.param_names)}
            
            # 创建模型并计算TTE
            model = SimplifiedBatteryModel(params)
            tte_samples[i] = model.time_to_empty(soc_initial)
            power_samples[i] = model.total_power()
            
            if verbose and (i + 1) % 500 == 0:
                print(f"  Progress: {i+1}/{n_samples}")
        
        # 转换为小时
        tte_hours = tte_samples / 3600
        
        # 计算统计量
        results = {
            'scenario': scenario_name,
            'soc_initial': soc_initial,
            'n_samples': n_samples,
            'tte_samples': tte_samples,
            'tte_hours': tte_hours,
            'power_samples': power_samples,
            'statistics': {
                'mean': np.mean(tte_hours),
                'std': np.std(tte_hours),
                'median': np.median(tte_hours),
                'p5': np.percentile(tte_hours, 5),
                'p25': np.percentile(tte_hours, 25),
                'p75': np.percentile(tte_hours, 75),
                'p95': np.percentile(tte_hours, 95),
                'min': np.min(tte_hours),
                'max': np.max(tte_hours),
                'cv': np.std(tte_hours) / np.mean(tte_hours),  # 变异系数
            },
            'power_statistics': {
                'mean': np.mean(power_samples),
                'std': np.std(power_samples),
            }
        }
        
        self.results = results
        return results
    
    def run_sobol_analysis(self, samples: np.ndarray, 
                           tte_samples: np.ndarray) -> Dict:
        """运行Sobol敏感性分析
        
        Args:
            samples: Saltelli采样矩阵
            tte_samples: 对应的TTE输出
        
        Returns:
            Sobol分析结果
        """
        if not HAS_SALIB:
            return self._simplified_sensitivity(samples, tte_samples)
        
        # 定义问题
        problem = {
            'num_vars': self.sampler.n_params,
            'names': self.sampler.param_names,
            'bounds': []
        }
        
        for name in self.sampler.param_names:
            spec = self.sampler.param_specs[name]
            if spec.bounds:
                problem['bounds'].append(list(spec.bounds))
            else:
                low = spec.mean - 3 * spec.std
                high = spec.mean + 3 * spec.std
                problem['bounds'].append([low, high])
        
        # Sobol分析
        Si = sobol.analyze(problem, tte_samples, calc_second_order=False)
        
        results = {
            'S1': dict(zip(self.sampler.param_names, Si['S1'])),
            'S1_conf': dict(zip(self.sampler.param_names, Si['S1_conf'])),
            'ST': dict(zip(self.sampler.param_names, Si['ST'])),
            'ST_conf': dict(zip(self.sampler.param_names, Si['ST_conf'])),
        }
        
        # 按类别聚合
        categories = {'battery': 0, 'power': 0, 'behavior': 0, 'environment': 0}
        for name in self.sampler.param_names:
            cat = self.sampler.param_specs[name].category
            categories[cat] += results['S1'][name]
        
        results['category_contribution'] = categories
        
        return results
    
    def _simplified_sensitivity(self, samples: np.ndarray, 
                                tte_samples: np.ndarray) -> Dict:
        """简化的敏感性分析（无SALib时使用）"""
        # 使用相关系数作为近似
        correlations = {}
        for i, name in enumerate(self.sampler.param_names):
            corr = np.corrcoef(samples[:, i], tte_samples)[0, 1]
            correlations[name] = corr**2  # R^2 作为近似敏感性
        
        # 归一化
        total = sum(correlations.values())
        if total > 0:
            for name in correlations:
                correlations[name] /= total
        
        # 按类别聚合
        categories = {'battery': 0, 'power': 0, 'behavior': 0, 'environment': 0}
        for name, val in correlations.items():
            cat = self.sampler.param_specs[name].category
            categories[cat] += val
        
        return {
            'S1': correlations,
            'S1_conf': {name: 0.05 for name in correlations},
            'ST': correlations,  # 简化版不区分S1和ST
            'ST_conf': {name: 0.05 for name in correlations},
            'category_contribution': categories,
        }


# ============================================================================
# 多场景分析
# ============================================================================

def define_scenarios() -> Dict[str, Dict]:
    """定义使用场景"""
    return {
        'idle': {
            'name': 'Idle (Screen Off)',
            'brightness': 0.0,
            'cpu_load': 5.0,
            'wifi_activity': 0.05,
        },
        'light': {
            'name': 'Light Use',
            'brightness': 30.0,
            'cpu_load': 20.0,
            'wifi_activity': 0.2,
        },
        'moderate': {
            'name': 'Moderate Use',
            'brightness': 50.0,
            'cpu_load': 40.0,
            'wifi_activity': 0.4,
        },
        'heavy': {
            'name': 'Heavy Use',
            'brightness': 80.0,
            'cpu_load': 70.0,
            'wifi_activity': 0.6,
        },
        'extreme': {
            'name': 'Extreme Use',
            'brightness': 100.0,
            'cpu_load': 95.0,
            'wifi_activity': 0.5,
        },
    }


def run_multi_scenario_analysis(n_samples: int = 1000, 
                                 seed: int = 42) -> Dict:
    """多场景Monte Carlo分析
    
    Args:
        n_samples: 每个场景的采样数
        seed: 随机种子
    
    Returns:
        所有场景的结果
    """
    scenarios = define_scenarios()
    results = {}
    
    # 创建采样器（只对电池和功耗参数采样，行为参数由场景决定）
    battery_power_params = {k: v for k, v in UNCERTAINTY_PARAMS.items() 
                           if v.category in ['battery', 'power', 'environment']}
    sampler = MonteCarloSampler(battery_power_params)
    simulator = MonteCarloSimulator(sampler)
    
    # 采样一次，用于所有场景
    samples = sampler.sample_random(n_samples, seed=seed)
    
    print("=" * 70)
    print("Q2: Multi-Scenario Monte Carlo Analysis")
    print("=" * 70)
    
    for scenario_key, scenario_config in scenarios.items():
        print(f"\n[{scenario_config['name']}]")
        
        # 将场景参数添加到采样
        scenario_samples = samples.copy()
        
        # 运行仿真
        tte_samples = np.zeros(n_samples)
        power_samples = np.zeros(n_samples)
        
        for i in range(n_samples):
            # 基础参数
            params = {name: scenario_samples[i, j] 
                      for j, name in enumerate(sampler.param_names)}
            # 添加场景参数
            params['brightness'] = scenario_config['brightness']
            params['cpu_load'] = scenario_config['cpu_load']
            params['wifi_activity'] = scenario_config['wifi_activity']
            
            model = SimplifiedBatteryModel(params)
            tte_samples[i] = model.time_to_empty()
            power_samples[i] = model.total_power()
        
        tte_hours = tte_samples / 3600
        
        results[scenario_key] = {
            'name': scenario_config['name'],
            'tte_hours': tte_hours,
            'power_mw': power_samples,
            'mean': np.mean(tte_hours),
            'std': np.std(tte_hours),
            'p5': np.percentile(tte_hours, 5),
            'p95': np.percentile(tte_hours, 95),
            'power_mean': np.mean(power_samples),
        }
        
        print(f"  Mean TTE: {results[scenario_key]['mean']:.2f} h")
        print(f"  90% CI: [{results[scenario_key]['p5']:.2f}, {results[scenario_key]['p95']:.2f}] h")
        print(f"  Power: {results[scenario_key]['power_mean']:.0f} mW")
    
    return results


# ============================================================================
# SOC不确定性锥图（时间演化的不确定性）
# ============================================================================

def generate_soc_uncertainty_cone(n_samples: int = 500, 
                                   scenario: str = 'moderate',
                                   t_max_hours: float = 12.0,
                                   seed: int = 42) -> Dict:
    """生成SOC不确定性锥图数据
    
    Args:
        n_samples: 采样数
        scenario: 使用场景
        t_max_hours: 最大仿真时间 (小时)
        seed: 随机种子
    
    Returns:
        不确定性锥图数据
    """
    scenarios = define_scenarios()
    scenario_config = scenarios.get(scenario, scenarios['moderate'])
    
    # 创建采样器
    battery_power_params = {k: v for k, v in UNCERTAINTY_PARAMS.items() 
                           if v.category in ['battery', 'power', 'environment']}
    sampler = MonteCarloSampler(battery_power_params)
    samples = sampler.sample_random(n_samples, seed=seed)
    
    # 时间网格
    t_max_sec = t_max_hours * 3600
    n_points = 200
    t_grid = np.linspace(0, t_max_sec, n_points)
    t_hours = t_grid / 3600
    
    # 存储所有SOC曲线
    soc_curves = np.zeros((n_samples, n_points))
    
    print(f"Generating SOC uncertainty cone ({n_samples} samples)...")
    
    for i in range(n_samples):
        params = {name: samples[i, j] 
                  for j, name in enumerate(sampler.param_names)}
        params['brightness'] = scenario_config['brightness']
        params['cpu_load'] = scenario_config['cpu_load']
        params['wifi_activity'] = scenario_config['wifi_activity']
        
        model = SimplifiedBatteryModel(params)
        
        # 简化：线性SOC下降
        C_eff = model.effective_capacity()
        P_total = model.total_power()
        dSOC_dt = -P_total / (model.V_nom * C_eff * 3600)
        
        soc = 1.0 + dSOC_dt * t_grid
        soc = np.clip(soc, 0, 1)
        soc_curves[i, :] = soc
    
    # 计算统计量
    soc_mean = np.mean(soc_curves, axis=0)
    soc_std = np.std(soc_curves, axis=0)
    soc_p5 = np.percentile(soc_curves, 5, axis=0)
    soc_p25 = np.percentile(soc_curves, 25, axis=0)
    soc_p75 = np.percentile(soc_curves, 75, axis=0)
    soc_p95 = np.percentile(soc_curves, 95, axis=0)
    
    return {
        't_hours': t_hours,
        'soc_curves': soc_curves,
        'soc_mean': soc_mean,
        'soc_std': soc_std,
        'soc_p5': soc_p5,
        'soc_p25': soc_p25,
        'soc_p75': soc_p75,
        'soc_p95': soc_p95,
        'scenario': scenario_config['name'],
    }


# ============================================================================
# 可视化
# ============================================================================

def plot_tte_distribution(results: Dict, ax=None, title=None):
    """绘制TTE概率分布"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    tte = results['tte_hours']
    result_stats = results['statistics']
    
    # 直方图
    n, bins, patches = ax.hist(tte, bins=50, density=True, alpha=0.7, 
                                color='steelblue', edgecolor='white')
    
    # 拟合正态分布
    x = np.linspace(tte.min(), tte.max(), 100)
    pdf = stats.norm.pdf(x, loc=result_stats['mean'], scale=result_stats['std'])
    ax.plot(x, pdf, 'r-', linewidth=2, label='Normal fit')
    
    # 标注统计量
    ax.axvline(result_stats['mean'], color='red', linestyle='--', linewidth=1.5,
               label=f'Mean = {result_stats["mean"]:.2f} h')
    ax.axvline(result_stats['p5'], color='orange', linestyle=':', linewidth=1.5,
               label=f'5th pct = {result_stats["p5"]:.2f} h')
    ax.axvline(result_stats['p95'], color='orange', linestyle=':', linewidth=1.5,
               label=f'95th pct = {result_stats["p95"]:.2f} h')
    
    ax.set_xlabel('Time-to-Empty (hours)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title(title or f'TTE Distribution ({results["scenario"]})', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_sobol_indices(sobol_results: Dict, ax=None, top_n: int = 8):
    """绘制Sobol敏感性指数"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    S1 = sobol_results['S1']
    ST = sobol_results['ST']
    
    # 按ST排序，取top_n
    sorted_params = sorted(ST.keys(), key=lambda x: ST[x], reverse=True)[:top_n]
    
    x = np.arange(len(sorted_params))
    width = 0.35
    
    s1_values = [S1[p] for p in sorted_params]
    st_values = [ST[p] for p in sorted_params]
    
    # 获取显示名称
    display_names = []
    for p in sorted_params:
        if p in UNCERTAINTY_PARAMS:
            display_names.append(UNCERTAINTY_PARAMS[p].name)
        else:
            display_names.append(p)
    
    bars1 = ax.bar(x - width/2, s1_values, width, label='First-order (S1)', 
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, st_values, width, label='Total-order (ST)', 
                   color='coral', alpha=0.8)
    
    ax.set_xlabel('Parameter', fontsize=12)
    ax.set_ylabel('Sensitivity Index', fontsize=12)
    ax.set_title('Sobol Sensitivity Analysis', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    return ax


def plot_uncertainty_decomposition(sobol_results: Dict, ax=None):
    """绘制不确定性来源分解饼图"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    categories = sobol_results['category_contribution']
    
    labels = ['Battery\nParameters', 'Power\nParameters', 
              'User\nBehavior', 'Environment']
    sizes = [categories['battery'], categories['power'], 
             categories['behavior'], categories['environment']]
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    explode = (0.05, 0.05, 0.05, 0.05)
    
    # 过滤掉零值
    non_zero = [(l, s, c, e) for l, s, c, e in zip(labels, sizes, colors, explode) if s > 0.01]
    if non_zero:
        labels, sizes, colors, explode = zip(*non_zero)
    
    wedges, texts, autotexts = ax.pie(
        sizes, explode=explode, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=90, pctdistance=0.6,
        textprops={'fontsize': 11}
    )
    
    ax.set_title('Uncertainty Decomposition by Source', fontsize=14)
    
    return ax


def plot_soc_uncertainty_cone(cone_data: Dict, ax=None):
    """绘制SOC不确定性锥图"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))
    
    t = cone_data['t_hours']
    
    # 90%置信区间
    ax.fill_between(t, cone_data['soc_p5'] * 100, cone_data['soc_p95'] * 100,
                    alpha=0.2, color='steelblue', label='90% CI')
    
    # 50%置信区间
    ax.fill_between(t, cone_data['soc_p25'] * 100, cone_data['soc_p75'] * 100,
                    alpha=0.4, color='steelblue', label='50% CI')
    
    # 均值曲线
    ax.plot(t, cone_data['soc_mean'] * 100, 'b-', linewidth=2.5, 
            label='Mean prediction')
    
    # 绘制几条随机样本
    n_show = min(20, cone_data['soc_curves'].shape[0])
    for i in range(n_show):
        ax.plot(t, cone_data['soc_curves'][i] * 100, 'gray', 
                alpha=0.1, linewidth=0.5)
    
    ax.set_xlabel('Time (hours)', fontsize=12)
    ax.set_ylabel('State of Charge (%)', fontsize=12)
    ax.set_title(f'SOC Prediction with Uncertainty ({cone_data["scenario"]})', fontsize=14)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_multi_scenario_comparison(results: Dict, ax=None):
    """绘制多场景TTE对比"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    scenarios = list(results.keys())
    names = [results[s]['name'] for s in scenarios]
    means = [results[s]['mean'] for s in scenarios]
    stds = [results[s]['std'] for s in scenarios]
    p5s = [results[s]['p5'] for s in scenarios]
    p95s = [results[s]['p95'] for s in scenarios]
    
    x = np.arange(len(scenarios))
    
    # 误差条
    errors = [[m - p5 for m, p5 in zip(means, p5s)],
              [p95 - m for m, p95 in zip(means, p95s)]]
    
    bars = ax.bar(x, means, yerr=errors, capsize=5, 
                  color='steelblue', alpha=0.8, edgecolor='white')
    
    # 添加数值标签
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + errors[1][i] + 0.3, f'{m:.1f}h', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.text(i, m - errors[0][i] - 0.5, f'+/-{s:.1f}h', 
                ha='center', va='top', fontsize=9, color='gray')
    
    ax.set_xlabel('Usage Scenario', fontsize=12)
    ax.set_ylabel('Time-to-Empty (hours)', fontsize=12)
    ax.set_title('Battery Life Prediction Across Scenarios\n(with 90% Confidence Intervals)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    
    return ax


# ============================================================================
# 主函数
# ============================================================================

def run_full_q2_analysis(n_mc_samples: int = 1000,
                         n_sobol_base: int = 256,
                         seed: int = 42,
                         save_figures: bool = True):
    """运行完整的Q2分析
    
    Args:
        n_mc_samples: Monte Carlo采样数
        n_sobol_base: Sobol分析基础采样数
        seed: 随机种子
        save_figures: 是否保存图片
    """
    print("=" * 70)
    print("Q2: Time-to-Empty Prediction with Uncertainty Quantification")
    print("=" * 70)
    print()
    
    output_dir = os.path.join(os.path.dirname(__file__), 'output', 'q2_figures')
    os.makedirs(output_dir, exist_ok=True)
    
    # ========== 1. 单场景Monte Carlo分析 ==========
    print("\n[1] Single Scenario Monte Carlo Analysis (Light Use)")
    print("-" * 50)
    
    sampler = MonteCarloSampler(UNCERTAINTY_PARAMS)
    simulator = MonteCarloSimulator(sampler)
    
    # 随机采样
    samples = sampler.sample_random(n_mc_samples, seed=seed)
    mc_results = simulator.run_simulation(samples, scenario_name='Light Use')
    
    stats = mc_results['statistics']
    print(f"\n  Results:")
    print(f"    Mean TTE:     {stats['mean']:.2f} hours")
    print(f"    Std Dev:      {stats['std']:.2f} hours")
    print(f"    Median:       {stats['median']:.2f} hours")
    print(f"    90% CI:       [{stats['p5']:.2f}, {stats['p95']:.2f}] hours")
    print(f"    CV (coef of var): {stats['cv']:.2%}")
    
    # ========== 2. Sobol敏感性分析 ==========
    print("\n[2] Sobol Sensitivity Analysis")
    print("-" * 50)
    
    if HAS_SALIB:
        saltelli_samples = sampler.sample_saltelli(n_sobol_base)
        print(f"  Saltelli samples: {saltelli_samples.shape[0]}")
        
        # 运行仿真
        tte_for_sobol = np.zeros(saltelli_samples.shape[0])
        for i in range(saltelli_samples.shape[0]):
            params = {name: saltelli_samples[i, j] 
                      for j, name in enumerate(sampler.param_names)}
            model = SimplifiedBatteryModel(params)
            tte_for_sobol[i] = model.time_to_empty()
        
        sobol_results = simulator.run_sobol_analysis(saltelli_samples, tte_for_sobol)
    else:
        sobol_results = simulator.run_sobol_analysis(samples, mc_results['tte_samples'])
    
    print("\n  First-order indices (S1):")
    for name, val in sorted(sobol_results['S1'].items(), key=lambda x: -x[1])[:5]:
        print(f"    {UNCERTAINTY_PARAMS[name].name}: {val:.3f}")
    
    print("\n  Uncertainty decomposition by source:")
    for cat, val in sobol_results['category_contribution'].items():
        print(f"    {cat.capitalize()}: {val:.1%}")
    
    # ========== 3. 多场景分析 ==========
    print("\n[3] Multi-Scenario Analysis")
    print("-" * 50)
    
    multi_results = run_multi_scenario_analysis(n_samples=n_mc_samples, seed=seed)
    
    # ========== 4. SOC不确定性锥图 ==========
    print("\n[4] SOC Uncertainty Cone")
    print("-" * 50)
    
    cone_data = generate_soc_uncertainty_cone(n_samples=500, scenario='moderate')
    print(f"  Generated uncertainty cone for {cone_data['scenario']}")
    
    # ========== 5. 生成可视化 ==========
    print("\n[5] Generating Visualizations")
    print("-" * 50)
    
    # Figure 1: TTE分布
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    plot_tte_distribution(mc_results, ax1)
    if save_figures:
        fig1.savefig(os.path.join(output_dir, 'tte_distribution.png'), 
                     dpi=150, bbox_inches='tight')
        print(f"  Saved: tte_distribution.png")
    
    # Figure 2: Sobol指数
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    plot_sobol_indices(sobol_results, ax2)
    if save_figures:
        fig2.savefig(os.path.join(output_dir, 'sobol_indices.png'), 
                     dpi=150, bbox_inches='tight')
        print(f"  Saved: sobol_indices.png")
    
    # Figure 3: 不确定性分解
    fig3, ax3 = plt.subplots(figsize=(8, 8))
    plot_uncertainty_decomposition(sobol_results, ax3)
    if save_figures:
        fig3.savefig(os.path.join(output_dir, 'uncertainty_decomposition.png'), 
                     dpi=150, bbox_inches='tight')
        print(f"  Saved: uncertainty_decomposition.png")
    
    # Figure 4: SOC不确定性锥
    fig4, ax4 = plt.subplots(figsize=(12, 7))
    plot_soc_uncertainty_cone(cone_data, ax4)
    if save_figures:
        fig4.savefig(os.path.join(output_dir, 'soc_uncertainty_cone.png'), 
                     dpi=150, bbox_inches='tight')
        print(f"  Saved: soc_uncertainty_cone.png")
    
    # Figure 5: 多场景对比
    fig5, ax5 = plt.subplots(figsize=(12, 6))
    plot_multi_scenario_comparison(multi_results, ax5)
    if save_figures:
        fig5.savefig(os.path.join(output_dir, 'scenario_comparison.png'), 
                     dpi=150, bbox_inches='tight')
        print(f"  Saved: scenario_comparison.png")
    
    # Figure 6: 综合仪表盘
    fig6 = plt.figure(figsize=(16, 12))
    
    ax6_1 = fig6.add_subplot(2, 2, 1)
    plot_tte_distribution(mc_results, ax6_1, title='TTE Distribution (Light Use)')
    
    ax6_2 = fig6.add_subplot(2, 2, 2)
    plot_uncertainty_decomposition(sobol_results, ax6_2)
    
    ax6_3 = fig6.add_subplot(2, 2, 3)
    plot_soc_uncertainty_cone(cone_data, ax6_3)
    
    ax6_4 = fig6.add_subplot(2, 2, 4)
    plot_multi_scenario_comparison(multi_results, ax6_4)
    
    fig6.suptitle('Q2: Time-to-Empty Prediction Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_figures:
        fig6.savefig(os.path.join(output_dir, 'q2_dashboard.png'), 
                     dpi=150, bbox_inches='tight')
        print(f"  Saved: q2_dashboard.png")
    
    print(f"\nAll figures saved to: {output_dir}")
    
    # ========== 6. 输出表格数据（用于论文） ==========
    print("\n" + "=" * 70)
    print("SUMMARY TABLES FOR PAPER")
    print("=" * 70)
    
    print("\nTable 1: Multi-Scenario TTE Predictions")
    print("-" * 70)
    print(f"{'Scenario':<20} {'Mean (h)':<12} {'Std (h)':<10} {'90% CI':<20} {'Power (mW)':<12}")
    print("-" * 70)
    for key, res in multi_results.items():
        ci_str = f"[{res['p5']:.1f}, {res['p95']:.1f}]"
        print(f"{res['name']:<20} {res['mean']:<12.2f} {res['std']:<10.2f} {ci_str:<20} {res['power_mean']:<12.0f}")
    
    print("\nTable 2: Sobol Sensitivity Indices (Top 5)")
    print("-" * 50)
    print(f"{'Parameter':<25} {'S1':<10} {'ST':<10}")
    print("-" * 50)
    for name, val in sorted(sobol_results['S1'].items(), key=lambda x: -x[1])[:5]:
        display_name = UNCERTAINTY_PARAMS[name].name
        st_val = sobol_results['ST'][name]
        print(f"{display_name:<25} {val:<10.3f} {st_val:<10.3f}")
    
    print("\nTable 3: Uncertainty Source Contribution")
    print("-" * 40)
    for cat, val in sorted(sobol_results['category_contribution'].items(), key=lambda x: -x[1]):
        print(f"  {cat.capitalize():<20} {val:>8.1%}")
    
    print("\n" + "=" * 70)
    print("Q2 Analysis Complete!")
    print("=" * 70)
    
    return {
        'mc_results': mc_results,
        'sobol_results': sobol_results,
        'multi_results': multi_results,
        'cone_data': cone_data,
    }


if __name__ == "__main__":
    results = run_full_q2_analysis(
        n_mc_samples=1000,
        n_sobol_base=256,
        seed=42,
        save_figures=True
    )
    
    # 显示图形
    plt.show()
