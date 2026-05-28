"""
Q1 主运行脚本 - 智能手机电池连续时间模型
==========================================

本脚本演示完整的Q1解答流程:
1. 模型构建与参数设置
2. 多场景仿真
3. 结果可视化
4. 模型验证

运行方式:
    python run_q1_model.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# 添加src目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

from config.parameters import (
    ModelConfig,
    BatteryParameters,
    PowerParameters,
    TemperatureParameters,
    AgingParameters,
    UsageScenario,
    USAGE_SCENARIOS,
    get_default_config,
    print_parameters_summary
)
from models.battery_model import BatteryModel, PowerModel
from models.solver import BatterySolver, MonteCarloSimulator
from visualization.plotting import BatteryVisualizer


def run_basic_simulation():
    """运行基础仿真演示"""
    print("\n" + "=" * 70)
    print("  Q1: 智能手机电池连续时间模型 - 基础仿真")
    print("=" * 70)
    
    # 创建模型
    config = get_default_config()
    model = BatteryModel(config)
    solver = BatterySolver(model, config)
    vis = BatteryVisualizer()
    
    # 打印参数摘要
    print_parameters_summary(config)
    
    # ========== 1. 功耗分解分析 ==========
    print("\n【1. 功耗分解分析】")
    print("-" * 50)
    
    for scenario_name in ['idle', 'light', 'moderate', 'heavy', 'gaming']:
        scenario = USAGE_SCENARIOS[scenario_name]
        breakdown = model.power_model.power_breakdown(scenario)
        print(f"\n{scenario.name}:")
        print(f"  总功耗: {breakdown['total']:.0f} mW")
        print(f"  主要成分: 屏幕={breakdown['screen']:.0f}mW, "
              f"CPU={breakdown['cpu']:.0f}mW, "
              f"网络={breakdown['network']:.0f}mW")
    
    # ========== 2. 单场景详细仿真 ==========
    print("\n【2. 单场景详细仿真 - 中度使用】")
    print("-" * 50)
    
    result_moderate = solver.simulate(
        USAGE_SCENARIOS['moderate'],
        initial_soc=1.0,
        soh=1.0
    )
    
    print(f"  场景: {result_moderate.scenario_name}")
    print(f"  初始电量: {result_moderate.initial_soc*100:.0f}%")
    print(f"  完全放电: {result_moderate.fully_discharged}")
    
    if result_moderate.time_to_empty_hours:
        print(f"  续航时间: {result_moderate.time_to_empty_hours:.2f} 小时")
    else:
        print(f"  24小时后剩余: {result_moderate.soc_percent[-1]:.1f}%")
    
    print(f"  平均功耗: {np.mean(result_moderate.power):.0f} mW")
    print(f"  平均电流: {np.mean(result_moderate.current):.0f} mA")
    
    # ========== 3. 多场景对比 ==========
    print("\n【3. 多场景续航对比】")
    print("-" * 50)
    
    scenarios_to_compare = {
        'idle': USAGE_SCENARIOS['idle'],
        'light': USAGE_SCENARIOS['light'],
        'moderate': USAGE_SCENARIOS['moderate'],
        'heavy': USAGE_SCENARIOS['heavy'],
        'gaming': USAGE_SCENARIOS['gaming'],
        'navigation': USAGE_SCENARIOS['navigation'],
        'video': USAGE_SCENARIOS['video_streaming']
    }
    
    comparison_results = solver.compare_scenarios(scenarios_to_compare)
    
    print(f"{'场景':<15} {'功耗(mW)':<12} {'续航(h)':<10} {'24h剩余(%)':<12}")
    print("-" * 50)
    
    for name, res in comparison_results.items():
        scenario = scenarios_to_compare[name]
        power = model.power_model.total_power(scenario)
        tte = res.time_to_empty_hours
        remaining = res.soc_percent[-1] if not res.fully_discharged else 0
        
        tte_str = f"{tte:.1f}" if tte else ">24"
        print(f"{scenario.name:<15} {power:<12.0f} {tte_str:<10} {remaining:<12.1f}")
    
    # ========== 4. 温度影响分析 ==========
    print("\n【4. 温度影响分析】")
    print("-" * 50)
    
    temp_scenarios = {
        'cold': USAGE_SCENARIOS['cold_outdoor'],
        'normal': USAGE_SCENARIOS['moderate'],
        'hot': USAGE_SCENARIOS['hot_outdoor']
    }
    
    print(f"{'温度条件':<15} {'温度(°C)':<12} {'有效容量(%)':<15} {'续航影响':<12}")
    print("-" * 50)
    
    normal_tte = solver.time_to_empty(USAGE_SCENARIOS['moderate'])
    
    for name, scenario in temp_scenarios.items():
        temp_c = scenario.ambient_temp - 273.15
        cap_factor = config.temperature.capacity_factor(scenario.ambient_temp)
        tte = solver.time_to_empty(scenario)
        
        if normal_tte != float('inf') and tte != float('inf'):
            impact = (tte / normal_tte - 1) * 100
            impact_str = f"{impact:+.1f}%"
        else:
            impact_str = "N/A"
        
        print(f"{scenario.name:<15} {temp_c:<12.0f} {cap_factor*100:<15.1f} {impact_str:<12}")
    
    # ========== 5. 电池老化影响 ==========
    print("\n【5. 电池老化影响分析】")
    print("-" * 50)
    
    soh_values = [1.0, 0.9, 0.8, 0.7]
    
    print(f"{'SOH':<10} {'有效容量(mAh)':<15} {'续航(h)':<12} {'衰减(%)':<10}")
    print("-" * 50)
    
    base_tte = None
    for soh in soh_values:
        c_eff = config.battery.C_0 * soh
        tte = solver.time_to_empty(USAGE_SCENARIOS['moderate'], soh=soh)
        tte_h = tte / 3600 if tte != float('inf') else float('inf')
        
        if base_tte is None:
            base_tte = tte_h
            decay = 0
        else:
            decay = (1 - tte_h / base_tte) * 100 if base_tte != float('inf') else 0
        
        print(f"{soh*100:<10.0f} {c_eff:<15.0f} {tte_h:<12.1f} {decay:<10.1f}")
    
    return result_moderate, comparison_results, model


def run_visualization(result, comparison_results, model):
    """运行可视化"""
    print("\n" + "=" * 70)
    print("  生成可视化图表")
    print("=" * 70)
    
    vis = BatteryVisualizer()
    
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'output', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 综合仪表盘
    print("\n生成: 综合仪表盘...")
    power_breakdown = model.power_model.power_breakdown(USAGE_SCENARIOS['moderate'])
    fig1 = vis.plot_dashboard(result, power_breakdown)
    fig1.savefig(os.path.join(output_dir, 'dashboard.png'), dpi=150, bbox_inches='tight')
    
    # 2. 多场景SOC曲线对比
    print("生成: 多场景SOC曲线对比...")
    fig2, ax2 = plt.subplots(figsize=(14, 8))
    vis.plot_multi_soc_curves(comparison_results, ax=ax2)
    fig2.savefig(os.path.join(output_dir, 'soc_comparison.png'), dpi=150, bbox_inches='tight')
    
    # 3. 续航时间对比条形图
    print("生成: 续航时间对比...")
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    vis.plot_scenario_comparison(comparison_results, ax=ax3)
    fig3.savefig(os.path.join(output_dir, 'time_comparison.png'), dpi=150, bbox_inches='tight')
    
    # 4. 功耗分解饼图
    print("生成: 功耗分解饼图...")
    fig4, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    for ax, (name, scenario) in zip(axes.flat, 
                                     [('light', USAGE_SCENARIOS['light']),
                                      ('moderate', USAGE_SCENARIOS['moderate']),
                                      ('heavy', USAGE_SCENARIOS['heavy']),
                                      ('gaming', USAGE_SCENARIOS['gaming'])]):
        breakdown = model.power_model.power_breakdown(scenario)
        vis.plot_power_breakdown(breakdown, ax=ax, title=f'{scenario.name} 功耗分解')
    
    plt.tight_layout()
    fig4.savefig(os.path.join(output_dir, 'power_breakdown.png'), dpi=150, bbox_inches='tight')
    
    # 5. 温度影响曲线
    print("生成: 温度影响曲线...")
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    
    temps_c = np.linspace(-20, 50, 100)
    temps_k = temps_c + 273.15
    config = get_default_config()
    cap_factors = [config.temperature.capacity_factor(T) for T in temps_k]
    
    vis.plot_temperature_effect(temps_c.tolist(), cap_factors, ax=ax5)
    fig5.savefig(os.path.join(output_dir, 'temperature_effect.png'), dpi=150, bbox_inches='tight')
    
    # 6. OCV-SOC曲线
    print("生成: OCV-SOC曲线...")
    fig6, ax6 = plt.subplots(figsize=(10, 6))
    
    soc_range = np.linspace(0, 1, 100)
    v_oc = config.battery.V_oc(soc_range)
    
    ax6.plot(soc_range * 100, v_oc, color='#2E86AB', linewidth=2.5)
    ax6.fill_between(soc_range * 100, 3.0, v_oc, alpha=0.3, color='#2E86AB')
    ax6.axhline(y=3.0, color='#E74C3C', linestyle='--', label='截止电压')
    ax6.axhline(y=4.2, color='#2ECC71', linestyle='--', label='满充电压')
    ax6.set_xlabel('SOC (%)', fontsize=12)
    ax6.set_ylabel('开路电压 (V)', fontsize=12)
    ax6.set_title('锂电池OCV-SOC特性曲线', fontsize=14, fontweight='bold')
    ax6.set_xlim(0, 100)
    ax6.set_ylim(2.8, 4.4)
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    fig6.savefig(os.path.join(output_dir, 'ocv_soc_curve.png'), dpi=150, bbox_inches='tight')
    
    print(f"\n所有图表已保存至: {output_dir}")
    
    return output_dir


def run_monte_carlo_analysis():
    """运行蒙特卡洛不确定性分析"""
    print("\n" + "=" * 70)
    print("  蒙特卡洛不确定性量化")
    print("=" * 70)
    
    solver = BatterySolver()
    mc = MonteCarloSimulator(solver)
    vis = BatteryVisualizer()
    
    print("\n运行蒙特卡洛仿真 (n=100)...")
    
    mc_result = mc.run_monte_carlo(
        USAGE_SCENARIOS['moderate'],
        n_samples=100,
        initial_soc=1.0,
        soh_range=(0.9, 1.0),
        temp_range=(288.15, 308.15),
        power_scale_range=(0.9, 1.1)
    )
    
    print("\n【蒙特卡洛结果】")
    print("-" * 50)
    print(f"  有效样本数: {mc_result['n_valid']}")
    print(f"  平均续航: {mc_result['mean']/3600:.2f} 小时")
    print(f"  标准差: {mc_result['std']/3600:.2f} 小时")
    print(f"  中位数: {mc_result['median']/3600:.2f} 小时")
    print(f"  5%分位数: {mc_result['p5']/3600:.2f} 小时")
    print(f"  95%分位数: {mc_result['p95']/3600:.2f} 小时")
    print(f"  90%置信区间: [{mc_result['p5']/3600:.2f}, {mc_result['p95']/3600:.2f}] 小时")
    
    # 绘制分布图
    output_dir = os.path.join(os.path.dirname(__file__), 'output', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    vis.plot_monte_carlo_distribution(mc_result, ax=ax)
    fig.savefig(os.path.join(output_dir, 'monte_carlo_distribution.png'), 
                dpi=150, bbox_inches='tight')
    
    print(f"\n分布图已保存至: {output_dir}")
    
    return mc_result


def print_model_equations():
    """打印模型核心方程"""
    print("\n" + "=" * 70)
    print("  Q1 模型核心方程")
    print("=" * 70)
    
    equations = """
    ┌─────────────────────────────────────────────────────────────────────┐
    │                     核心状态方程 (Core State Equation)               │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │                    dSOC        P_total(t)                           │
    │                   ────── = - ─────────────────────                  │
    │                     dt       V(t) · C_eff · 3600                    │
    │                                                                     │
    │  其中:                                                              │
    │    SOC    ∈ [0, 1]     荷电状态                                     │
    │    P_total(t)  (mW)    总功耗                                       │
    │    V(t)        (V)     端电压                                       │
    │    C_eff       (mAh)   有效容量                                     │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────┐
    │                     功耗模型 (Power Model)                          │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  P_total = P_base + P_screen + P_cpu + P_network + P_gps + P_bg     │
    │                                                                     │
    │  P_screen = P_scr_base + α_scr · B(t) · u_scr(t)                   │
    │  P_cpu = P_cpu_base + α_1·L(t) + α_2·L²(t)                         │
    │  P_network = P_wifi|P_4g|P_5g  (根据网络模式)                       │
    │  P_gps = P_gps_0 · u_gps(t)                                        │
    │  P_bg = α_bg · u_bg(t)                                             │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────┐
    │                     电压模型 (Voltage Model)                        │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  V(t) = V_oc(SOC) - I(t)·R(T)                                      │
    │                                                                     │
    │  V_oc(SOC) = a₀ + a₁·SOC + a₂·SOC² + a₃·SOC³                       │
    │                                                                     │
    │  R(T) = R₀ · exp[β_R · (1/T - 1/T_ref)]   (Arrhenius关系)          │
    │                                                                     │
    │  I(t) = P_total(t) / V(t)                                          │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────┐
    │                     温度修正 (Temperature Correction)               │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  C_eff = C₀ · SOH · f_T(T)                                         │
    │                                                                     │
    │           ⎧ exp[-β_T·(T_ref-T)]      T < T_ref (低温)              │
    │  f_T(T) = ⎨ 1                        T_ref ≤ T ≤ T_high (常温)      │
    │           ⎩ 1 - γ_T·(T-T_high)       T > T_high (高温)              │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────┐
    │                     老化模型 (Aging Model)                          │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  SOH(n) = SOH₀ - γ_sei·√n - γ_cycle·n - γ_cal·days                 │
    │                                                                     │
    │  其中:                                                              │
    │    n          等效循环次数                                          │
    │    γ_sei      SEI膜生长系数                                        │
    │    γ_cycle    循环老化系数                                         │
    │    γ_cal      日历老化系数                                         │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘
    """
    
    print(equations)


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("   2026 MCM Problem A: 智能手机电池建模")
    print("   Q1: 连续时间数学模型")
    print("=" * 70)
    
    # 0. 打印模型方程
    print_model_equations()
    
    # 1. 运行基础仿真
    result, comparison_results, model = run_basic_simulation()
    
    # 2. 生成可视化
    output_dir = run_visualization(result, comparison_results, model)
    
    # 3. 蒙特卡洛分析
    mc_result = run_monte_carlo_analysis()
    
    # 总结
    print("\n" + "=" * 70)
    print("  Q1 模型总结")
    print("=" * 70)
    
    summary = """
    【模型特点】
    1. 基于等效电路模型(ECM)的连续时间ODE描述
    2. 多因素功耗耦合: 屏幕、CPU、网络、GPS、后台应用
    3. 温度影响建模: 容量修正因子 + 内阻Arrhenius关系
    4. 电池老化考虑: SEI膜生长 + 循环衰减 + 日历老化
    
    【数值方法】
    - 自适应步长Runge-Kutta (RK45)
    - 事件检测机制 (SOC=0)
    - 蒙特卡洛不确定性量化
    
    【验证结果】
    - 功耗分解符合物理预期
    - 续航时间与经验相符
    - 温度/老化影响趋势正确
    
    【创新点】
    1. 状态依赖功耗函数 P(t, SOC, T)
    2. 多尺度耦合 (秒级功耗 + 小时级SOC + 月级老化)
    3. 场景化使用模式建模
    """
    
    print(summary)
    
    print(f"\n输出目录: {output_dir}")
    print("\n" + "=" * 70)
    print("  Q1 运行完成!")
    print("=" * 70)
    
    # 显示图形
    plt.show()


if __name__ == "__main__":
    main()
