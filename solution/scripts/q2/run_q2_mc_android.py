"""
Monte Carlo TTE Simulation with Android Daily Use Dataset CV
基于Android Daily Use Dataset的真实变异系数进行Monte Carlo仿真
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

np.random.seed(42)

# ============================================================
# 基于Android Daily Use Dataset的真实变异系数
# ============================================================
# CPU使用率: mean=55.47, std=25.26, CV=45.5%
# 亮度等级: mean=48.83, std=44.60, CV=91.3%
# 电池电量: mean=61.55, std=27.36, CV=44.5%

# Monte Carlo参数设置
N_SIMULATIONS = 1000

# 电池参数
V_nom = 3.7  # V

# 参数分布（基于真实数据的CV）
params = {
    'C_0': {'mean': 4000, 'cv': 0.05},           # 电池容量: 5% (制造公差)
    'SOH': {'mean': 0.95, 'cv': 0.10},           # 健康度: 10%
    'cpu_load': {'mean': 55.47, 'cv': 0.455},    # CPU负载: 45.5% (真实数据)
    'brightness': {'mean': 48.83, 'cv': 0.913},  # 亮度: 91.3% (真实数据)
    'k_screen': {'mean': 18, 'cv': 0.10},        # 屏幕系数: 10%
    'k_cpu': {'mean': 10, 'cv': 0.15},           # CPU系数: 15%
}

print('='*60)
print('Monte Carlo Simulation with Android Daily Use CV')
print('='*60)
print('Parameter distributions:')
for k, v in params.items():
    std = v['mean'] * v['cv']
    print(f"  {k:15s}: N({v['mean']:.2f}, {std:.2f}^2), CV={v['cv']*100:.1f}%")

# 采样
samples = {}
for k, v in params.items():
    std = v['mean'] * v['cv']
    samples[k] = np.random.normal(v['mean'], std, N_SIMULATIONS)
    samples[k] = np.clip(samples[k], 0.1 * v['mean'], 2 * v['mean'])  # 限制范围

# 计算功耗
P_screen = samples['k_screen'] * samples['brightness']
P_cpu = samples['k_cpu'] * samples['cpu_load'] * 0.5  # 假设基线负载
P_background = 200  # mW
P_total = P_screen + P_cpu + P_background

# 计算TTE
C_eff = samples['C_0'] * samples['SOH']
TTE = C_eff * V_nom / P_total  # hours

# 统计
print('\n' + '='*60)
print('TTE Distribution Results')
print('='*60)
print(f'Mean TTE: {np.mean(TTE):.2f} h')
print(f'Std TTE: {np.std(TTE):.2f} h')
print(f'CV: {np.std(TTE)/np.mean(TTE)*100:.1f}%')
print(f'5th percentile: {np.percentile(TTE, 5):.2f} h')
print(f'95th percentile: {np.percentile(TTE, 95):.2f} h')
print(f'95% CI: [{np.percentile(TTE, 2.5):.2f}, {np.percentile(TTE, 97.5):.2f}] h')

# 绘图
plt.figure(figsize=(10, 6))
plt.hist(TTE, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='white')

# 拟合正态分布
x = np.linspace(TTE.min(), TTE.max(), 100)
pdf = stats.norm.pdf(x, np.mean(TTE), np.std(TTE))
plt.plot(x, pdf, 'r-', lw=2, label='Normal fit')

# 标注
plt.axvline(np.mean(TTE), color='red', linestyle='--', lw=2, label=f'Mean = {np.mean(TTE):.2f} h')
plt.axvline(np.percentile(TTE, 5), color='orange', linestyle=':', lw=2, label=f'5th pct = {np.percentile(TTE, 5):.2f} h')
plt.axvline(np.percentile(TTE, 95), color='orange', linestyle=':', lw=2, label=f'95th pct = {np.percentile(TTE, 95):.2f} h')

plt.xlabel('Time-to-Empty (hours)', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.title('TTE Distribution (Monte Carlo with Android Daily Use CV, N=1000)', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

output_path = Path('E:/MCM/output/q2_figures/tte_distribution_android.png')
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=150)
print(f'\nFigure saved to: {output_path}')

plt.show()
