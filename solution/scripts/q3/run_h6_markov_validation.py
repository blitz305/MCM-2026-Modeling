"""
H6假设验证：一阶 vs 二阶马尔可夫链对比
==========================================

验证原理：
- H6假设用户行为服从马尔可夫性（无记忆性）
- 若成立，则下一状态仅依赖当前状态，与历史无关
- 验证方法：比较1阶CTMC与2阶马尔可夫链的TTE预测差异
- 若差异<5%，则支持H6假设（历史记忆效应可忽略）

输出:
- output/q3_sensitivity/h6_markov_validation.png
- 控制台统计结果
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from dataclasses import dataclass
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# 导入CTMC参数
from src.data.ctmc_estimator import (
    get_default_ctmc_params,
    KMEANS_SCENARIOS,
    SCENARIO_ORDER
)

# 设置中文字体
plt.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 输出目录
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output', 'q3_sensitivity')
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# 模型参数
# ============================================================================

@dataclass
class ModelParameters:
    """模型参数"""
    capacity_mah: float = 4000.0
    soh: float = 1.0
    v_nom: float = 3.7
    temperature_k: float = 298.15
    beta_t: float = 0.02
    
    # 功耗参数
    p_screen_base: float = 200.0
    k_screen: float = 18.0
    p_cpu_idle: float = 100.0
    k_cpu_linear: float = 10.0
    k_cpu_quad: float = 0.3
    p_wifi_active: float = 230.0
    p_cellular_active: float = 180.0
    p_gps_active: float = 150.0
    p_gpu_active: float = 1500.0
    p_base: float = 200.0


# 场景配置（与Q2/Q3保持一致）
SCENARIOS = {
    'idle': {
        'screen_on': False, 'brightness': 36, 'cpu_load': 44,
        'wifi_on': True, 'wifi_activity': 0.1,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 2,
    },
    'light': {
        'screen_on': True, 'brightness': 18, 'cpu_load': 38,
        'wifi_on': True, 'wifi_activity': 0.2,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 5,
    },
    'video': {
        'screen_on': True, 'brightness': 86, 'cpu_load': 55,
        'wifi_on': True, 'wifi_activity': 0.6,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 27,
    },
    'navigation': {
        'screen_on': False, 'brightness': 49, 'cpu_load': 62,
        'wifi_on': True, 'wifi_activity': 0.4,
        'cellular_on': True, 'cellular_activity': 0.3,
        'gps_on': True, 'gpu_load': 8,
    },
    'heavy': {
        'screen_on': True, 'brightness': 33, 'cpu_load': 88,
        'wifi_on': True, 'wifi_activity': 0.5,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 83,
    },
}


class BatteryModel:
    """电池模型"""
    
    def __init__(self, params: ModelParameters = None):
        self.params = params if params else ModelParameters()
    
    def temperature_factor(self, T: float = None) -> float:
        T = T if T is not None else self.params.temperature_k
        T_ref = 298.15
        T_high = 318.15
        
        if T < T_ref:
            return np.exp(-self.params.beta_t * (T_ref - T))
        elif T <= T_high:
            return 1.0
        else:
            return max(0.5, 1.0 - 0.005 * (T - T_high))
    
    def effective_capacity(self, T: float = None) -> float:
        return self.params.capacity_mah * self.params.soh * self.temperature_factor(T)
    
    def compute_power(self, scenario: Dict, noise_factor: float = 1.0) -> float:
        p = self.params
        
        if scenario.get('screen_on', True):
            P_screen = p.p_screen_base + p.k_screen * scenario.get('brightness', 50)
        else:
            P_screen = 0
        
        cpu_load = scenario.get('cpu_load', 30)
        P_cpu = p.p_cpu_idle + p.k_cpu_linear * cpu_load + p.k_cpu_quad * cpu_load**2
        
        if scenario.get('wifi_on', True):
            activity = scenario.get('wifi_activity', 0.3)
            P_wifi = 30 + (p.p_wifi_active - 30) * activity
        else:
            P_wifi = 0
        
        if scenario.get('cellular_on', False):
            activity = scenario.get('cellular_activity', 0.3)
            P_cellular = 20 + (p.p_cellular_active - 20) * activity
        else:
            P_cellular = 0
        
        if scenario.get('gps_on', False):
            P_gps = p.p_gps_active
        else:
            P_gps = 0
        
        gpu_load = scenario.get('gpu_load', 0)
        P_gpu = gpu_load / 100.0 * p.p_gpu_active
        
        P_total = (P_screen + P_cpu + P_wifi + P_cellular + P_gps + P_gpu + p.p_base) * noise_factor
        return P_total / 1000.0  # mW -> W


# ============================================================================
# 1阶马尔可夫链模拟器
# ============================================================================

class FirstOrderMarkov:
    """一阶马尔可夫链：P(S_{t+1} | S_t)"""
    
    def __init__(self, ctmc_params: Dict):
        self.states = ctmc_params['scenario_order']
        self.n_states = len(self.states)
        self.P_trans = ctmc_params['transition_matrix']
        self.residence_times = ctmc_params['residence_times']
        self.stationary_dist = ctmc_params['stationary_dist']
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
    
    def sample_initial_state(self) -> int:
        return np.random.choice(self.n_states, p=self.stationary_dist)
    
    def sample_next_state(self, current_state: int, prev_state: int = None) -> int:
        """一阶马尔可夫：忽略prev_state"""
        return np.random.choice(self.n_states, p=self.P_trans[current_state])
    
    def sample_residence_time(self, state: int) -> float:
        """驻留时间（指数分布，单位：秒）"""
        return np.random.exponential(self.residence_times[state] * 3600)


# ============================================================================
# 2阶马尔可夫链模拟器
# ============================================================================

class SecondOrderMarkov:
    """
    二阶马尔可夫链：P(S_{t+1} | S_t, S_{t-1})
    
    转移概率依赖于前两个状态，引入"记忆效应"：
    - 若前一状态与当前状态相同方向（如都是高功耗），更可能继续该方向
    - 若前一状态与当前状态方向相反，更可能回归均值
    """
    
    def __init__(self, ctmc_params: Dict, memory_strength: float = 0.3):
        """
        memory_strength: 记忆效应强度 [0, 1]
          - 0: 退化为一阶马尔可夫
          - 1: 完全由历史决定
        """
        self.states = ctmc_params['scenario_order']
        self.n_states = len(self.states)
        self.P_base = ctmc_params['transition_matrix'].copy()
        self.residence_times = ctmc_params['residence_times']
        self.stationary_dist = ctmc_params['stationary_dist']
        self.memory_strength = memory_strength
        
        # 状态"能量级别"（用于计算记忆效应方向）
        # Idle=0, Light=1, Video=2, Navigation=3, Heavy=4
        self.energy_levels = np.array([0, 1, 2, 3, 4])
    
    def sample_initial_state(self) -> int:
        return np.random.choice(self.n_states, p=self.stationary_dist)
    
    def sample_next_state(self, current_state: int, prev_state: int = None) -> int:
        """
        二阶马尔可夫：考虑prev_state的影响
        
        记忆效应逻辑：
        - 如果 prev → current 是"升级"（能量增加），则更可能继续升级
        - 如果 prev → current 是"降级"（能量减少），则更可能继续降级
        """
        if prev_state is None:
            # 第一次转移，退化为一阶
            return np.random.choice(self.n_states, p=self.P_base[current_state])
        
        # 计算趋势方向
        prev_energy = self.energy_levels[prev_state]
        curr_energy = self.energy_levels[current_state]
        trend = curr_energy - prev_energy  # >0: 升级, <0: 降级, =0: 持平
        
        # 调整转移概率
        P_adjusted = self.P_base[current_state].copy()
        
        if trend > 0:
            # 之前在升级，增加继续升级的概率
            for j in range(self.n_states):
                if self.energy_levels[j] > curr_energy:
                    P_adjusted[j] *= (1 + self.memory_strength)
                elif self.energy_levels[j] < curr_energy:
                    P_adjusted[j] *= (1 - self.memory_strength * 0.5)
        elif trend < 0:
            # 之前在降级，增加继续降级的概率
            for j in range(self.n_states):
                if self.energy_levels[j] < curr_energy:
                    P_adjusted[j] *= (1 + self.memory_strength)
                elif self.energy_levels[j] > curr_energy:
                    P_adjusted[j] *= (1 - self.memory_strength * 0.5)
        
        # 重新归一化
        P_adjusted = np.maximum(P_adjusted, 0.01)  # 避免零概率
        P_adjusted /= P_adjusted.sum()
        
        return np.random.choice(self.n_states, p=P_adjusted)
    
    def sample_residence_time(self, state: int) -> float:
        return np.random.exponential(self.residence_times[state] * 3600)


# ============================================================================
# Monte Carlo TTE模拟
# ============================================================================

def simulate_tte(markov_model, battery_model: BatteryModel, 
                 n_trajectories: int = 500, t_max_hours: float = 12) -> np.ndarray:
    """
    Monte Carlo模拟TTE分布
    
    Args:
        markov_model: 一阶或二阶马尔可夫模型
        battery_model: 电池模型
        n_trajectories: 轨迹数
        t_max_hours: 最大模拟时间
    
    Returns:
        TTE数组（小时）
    """
    all_ttes = []
    states = markov_model.states
    
    for _ in range(n_trajectories):
        soc = 1.0
        t = 0.0
        prev_state = None
        current_state = markov_model.sample_initial_state()
        
        while soc > 0 and t < t_max_hours * 3600:
            state_name = states[current_state]
            scenario = SCENARIOS[state_name]
            
            # 驻留时间
            residence_time = markov_model.sample_residence_time(current_state)
            
            # 功耗（带噪声）
            noise = np.clip(np.random.normal(0, 0.1), -0.2, 0.2)
            P_total = battery_model.compute_power(scenario, 1 + noise)
            
            # SOC变化
            C_eff = battery_model.effective_capacity()
            V = battery_model.params.v_nom
            dSOC_dt = -P_total / (V * C_eff * 3600)
            
            # 计算实际驻留时间（可能提前耗尽）
            if dSOC_dt < 0:
                time_to_zero = -soc / dSOC_dt
                actual_time = min(residence_time, time_to_zero)
            else:
                actual_time = residence_time
            
            soc += dSOC_dt * actual_time
            t += actual_time
            soc = max(0, soc)
            
            if soc <= 0:
                break
            
            # 状态转移（传递prev_state给二阶模型）
            next_state = markov_model.sample_next_state(current_state, prev_state)
            prev_state = current_state
            current_state = next_state
        
        all_ttes.append(t / 3600)
    
    return np.array(all_ttes)


# ============================================================================
# H6验证主函数
# ============================================================================

def validate_h6_markov_assumption(n_trajectories: int = 500, memory_strength: float = 0.3):
    """
    验证H6（马尔可夫用户行为）假设
    
    方法：比较1阶CTMC与2阶马尔可夫链的TTE差异
    判据：若差异<5%，则H6假设成立（历史记忆效应可忽略）
    """
    print("\n" + "=" * 70)
    print("H6 Hypothesis Validation: 1st-Order vs 2nd-Order Markov Comparison")
    print("=" * 70)
    
    # 加载CTMC参数
    ctmc_params = get_default_ctmc_params()
    print(f"\n  States: {ctmc_params['scenario_order']}")
    print(f"  Stationary distribution: {[f'{p:.3f}' for p in ctmc_params['stationary_dist']]}")
    
    # 初始化模型
    battery_model = BatteryModel()
    markov_1st = FirstOrderMarkov(ctmc_params)
    markov_2nd = SecondOrderMarkov(ctmc_params, memory_strength=memory_strength)
    
    print(f"\n  Configuration:")
    print(f"    N trajectories: {n_trajectories}")
    print(f"    2nd-order memory strength: {memory_strength}")
    
    # 模拟1阶马尔可夫
    print(f"\n  Simulating 1st-order Markov ({n_trajectories} trajectories)...")
    tte_1st = simulate_tte(markov_1st, battery_model, n_trajectories)
    
    # 模拟2阶马尔可夫
    print(f"  Simulating 2nd-order Markov ({n_trajectories} trajectories)...")
    tte_2nd = simulate_tte(markov_2nd, battery_model, n_trajectories)
    
    # 统计分析
    print("\n" + "-" * 50)
    print("  Results:")
    print("-" * 50)
    
    mean_1st = np.mean(tte_1st)
    std_1st = np.std(tte_1st)
    mean_2nd = np.mean(tte_2nd)
    std_2nd = np.std(tte_2nd)
    
    print(f"\n  1st-Order Markov (H6 assumed):")
    print(f"    Mean TTE:   {mean_1st:.2f} h")
    print(f"    Std TTE:    {std_1st:.2f} h")
    print(f"    90% CI:     [{np.percentile(tte_1st, 5):.2f}, {np.percentile(tte_1st, 95):.2f}] h")
    
    print(f"\n  2nd-Order Markov (memory effect):")
    print(f"    Mean TTE:   {mean_2nd:.2f} h")
    print(f"    Std TTE:    {std_2nd:.2f} h")
    print(f"    90% CI:     [{np.percentile(tte_2nd, 5):.2f}, {np.percentile(tte_2nd, 95):.2f}] h")
    
    # 差异分析
    mean_diff = abs(mean_2nd - mean_1st)
    mean_diff_pct = mean_diff / mean_1st * 100
    
    # KS检验
    ks_stat, ks_pvalue = stats.ks_2samp(tte_1st, tte_2nd)
    
    print(f"\n  Comparison:")
    print(f"    Mean difference: {mean_diff:.3f} h ({mean_diff_pct:.2f}%)")
    print(f"    KS statistic:    {ks_stat:.4f}")
    print(f"    KS p-value:      {ks_pvalue:.4f}")
    
    # 判定
    threshold = 5.0  # 5%阈值
    print("\n" + "-" * 50)
    print("  H6 Validation Result:")
    print("-" * 50)
    
    if mean_diff_pct < threshold:
        print(f"    ✓ Mean difference ({mean_diff_pct:.2f}%) < {threshold}% threshold")
        print(f"    ✓ H6 SUPPORTED: Memory effect is negligible")
        print(f"    → 1st-order Markov assumption is valid")
        h6_valid = True
    else:
        print(f"    ✗ Mean difference ({mean_diff_pct:.2f}%) >= {threshold}% threshold")
        print(f"    ✗ H6 NOT FULLY SUPPORTED: Memory effect may matter")
        h6_valid = False
    
    if ks_pvalue > 0.05:
        print(f"    ✓ KS test (p={ks_pvalue:.3f} > 0.05): Distributions not significantly different")
    else:
        print(f"    △ KS test (p={ks_pvalue:.3f} < 0.05): Distributions differ statistically")
    
    # =========================================================================
    # 绘图（单图：直方图对比）
    # =========================================================================
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    bins = np.linspace(min(tte_1st.min(), tte_2nd.min()), 
                       max(tte_1st.max(), tte_2nd.max()), 35)
    
    ax.hist(tte_1st, bins=bins, alpha=0.6, color='#3498DB', edgecolor='white',
            label=f'1st-Order Markov (Mean={mean_1st:.2f}h)', density=True)
    ax.hist(tte_2nd, bins=bins, alpha=0.6, color='#E74C3C', edgecolor='white',
            label=f'2nd-Order Markov (Mean={mean_2nd:.2f}h)', density=True)
    
    ax.axvline(mean_1st, color='#2980B9', linestyle='-', linewidth=2.5)
    ax.axvline(mean_2nd, color='#C0392B', linestyle='--', linewidth=2.5)
    
    ax.set_xlabel('Time-to-Empty (hours)', fontsize=30)
    ax.set_ylabel('Probability Density', fontsize=30)
    ax.legend(fontsize=26, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=26)
    
    # 添加差异标注
    textstr = f'Mean Diff: {mean_diff_pct:.2f}%\nKS p-value: {ks_pvalue:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.97, 0.75, textstr, transform=ax.transAxes, fontsize=28,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    # 添加验证结论作为标题
    ax.set_title('1st-Order vs 2nd-Order Markov TTE Distribution',
                 fontsize=30, fontweight='bold', color='#2C3E50')
    
    plt.tight_layout()
    
    output_path = os.path.join(OUTPUT_DIR, 'h6_markov_validation.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  Figure saved: {output_path}")
    plt.close()
    
    return {
        'h6_valid': h6_valid,
        'mean_1st': mean_1st,
        'mean_2nd': mean_2nd,
        'mean_diff_pct': mean_diff_pct,
        'ks_stat': ks_stat,
        'ks_pvalue': ks_pvalue,
        'tte_1st': tte_1st,
        'tte_2nd': tte_2nd,
    }


# ============================================================================
# 主函数
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("H6 Markov Assumption Validation")
    print("Comparing 1st-Order vs 2nd-Order Markov Chain TTE Predictions")
    print("=" * 70)
    
    # 运行验证
    results = validate_h6_markov_assumption(
        n_trajectories=500,
        memory_strength=0.3  # 中等强度的记忆效应
    )
    
    print("\n" + "=" * 70)
    print("Summary for LaTeX:")
    print("=" * 70)
    print(f"  1st-Order Mean: {results['mean_1st']:.2f} h")
    print(f"  2nd-Order Mean: {results['mean_2nd']:.2f} h")
    print(f"  Difference: {results['mean_diff_pct']:.2f}%")
    print(f"  H6 Valid: {results['h6_valid']}")
    print("=" * 70)
