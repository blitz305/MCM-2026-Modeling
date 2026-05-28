"""
生成TTE预测结果图（按场景和初始SOC展示）
用于Q2的TTE预测可视化

输出: output/q2_figures/tte_prediction.png
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# 配色方案
COLOR_PRIMARY = '#2E5A88'    # 深蓝
COLOR_SECONDARY = '#E67E22'  # 橙色
COLOR_POSITIVE = '#27AE60'   # 绿色
COLOR_NEUTRAL = '#7F8C8D'    # 灰色
COLOR_HIGH = '#E74C3C'       # 红色

# K-means 5场景功耗（来自论文）
scenarios = {
    'Idle': {'power': 0.45, 'color': COLOR_POSITIVE},
    'Light': {'power': 1.01, 'color': COLOR_PRIMARY},
    'Video': {'power': 1.78, 'color': COLOR_SECONDARY},
    'Navigation': {'power': 1.44, 'color': COLOR_NEUTRAL},
    'Heavy': {'power': 3.29, 'color': COLOR_HIGH},
}

# 电池参数
C_EFF = 4.0  # Ah
V_NOM = 3.7  # V

def calculate_TTE(power_w, soc_pct):
    """计算TTE (小时)"""
    return soc_pct / 100 * C_EFF * V_NOM / power_w

# 创建图表（只保留TTE vs SOC图）
fig, ax = plt.subplots(figsize=(7, 5))

scenario_names = list(scenarios.keys())

# ========== TTE与SOC线性关系 ==========
soc_range = np.linspace(0, 100, 100)

for name in scenario_names:
    power = scenarios[name]['power']
    color = scenarios[name]['color']
    tte_values = [calculate_TTE(power, soc) for soc in soc_range]
    ax.plot(soc_range, tte_values, color=color, linewidth=2, label=f'{name} ({power:.2f}W)')

ax.set_xlabel('Initial SOC (%)', fontsize=11)
ax.set_ylabel('Time-to-Empty (hours)', fontsize=11)
ax.set_title('TTE vs Initial SOC', fontsize=12, fontweight='bold')
ax.set_xlim(0, 100)
ax.set_ylim(0, 35)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='upper left', fontsize=9)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

# 保存图片
output_dir = 'output/q2_figures'
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'tte_prediction.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
print(f'Figure saved to: {output_path}')
plt.close()

# 打印TTE预测结果表
print("\nTTE预测结果汇总:")
print("-" * 60)
print(f"{'场景':<12} | {'功耗(W)':<8} | {'TTE@100%':<10} | {'TTE@80%':<10} | {'TTE@50%':<10}")
print("-" * 60)
for name in scenario_names:
    power = scenarios[name]['power']
    tte_100 = calculate_TTE(power, 100)
    tte_80 = calculate_TTE(power, 80)
    tte_50 = calculate_TTE(power, 50)
    print(f"{name:<12} | {power:<8.2f} | {tte_100:<10.2f}h | {tte_80:<10.2f}h | {tte_50:<10.2f}h")
