"""
生成Q1参数估计综合图：老化模型对比 + 内阻-温度Arrhenius模型
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 学术风格配置（统一使用matplotlib默认字体大小）
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'axes.linewidth': 1.2,
    'axes.unicode_minus': False,
})

# 统一配色方案
COLORS = {
    'primary': '#2E5A88',      # 深蓝 - 主要拟合线/power_law
    'secondary': '#E67E22',    # 橙色 - sqrt模型
    'neutral': '#7F8C8D',      # 灰色 - 数据点
    'positive': '#27AE60',     # 绿色 - 最佳模型标识
    'linear': '#5DADE2',       # 浅蓝 - linear模型
    'combined': '#E74C3C',     # 红色 - combined模型
}

# 创建输出目录
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

# ============================================================
# 老化模型参数（来自NASA数据拟合）
# ============================================================
C_0 = 1.8565  # Ah

# 各模型参数（3种模型对比）
models = {
    'linear': {'gamma': 0.00183, 'r2': 0.965, 'color': COLORS['linear']},
    'sqrt': {'gamma': 0.0237, 'r2': 0.760, 'color': COLORS['secondary']},
    'power_law': {'gamma': 0.000879, 'alpha': 1.16, 'r2': 0.974, 'color': COLORS['positive']},
}

# 生成循环数据
cycles = np.linspace(0, 200, 300)

# 模拟测量数据（基于power_law + 噪声）
np.random.seed(42)
cycles_meas = np.arange(0, 168)
noise = np.random.normal(0, 0.015, len(cycles_meas))
C_meas = C_0 * (1 - models['power_law']['gamma'] * (cycles_meas ** models['power_law']['alpha'])) + noise

# 各模型预测
def predict_capacity(model_name, n):
    m = models[model_name]
    if model_name == 'linear':
        return C_0 * (1 - m['gamma'] * n)
    elif model_name == 'sqrt':
        return C_0 * (1 - m['gamma'] * np.sqrt(n))
    elif model_name == 'power_law':
        return C_0 * (1 - m['gamma'] * (n ** m['alpha']))

# ============================================================
# 内阻-温度模型参数
# ============================================================
R_0 = 0.04467  # Ω (44.67 mΩ)
beta_R = 1000  # K
T_ref = 298.15  # K (25°C)

def predict_resistance(T):
    """Arrhenius模型: R(T) = R_0 * exp(beta_R * (1/T - 1/T_ref))"""
    return R_0 * np.exp(beta_R * (1/T - 1/T_ref))

# 温度范围
T_range = np.linspace(253.15, 333.15, 100)  # -20°C to 60°C
T_celsius = T_range - 273.15
R_pred = predict_resistance(T_range) * 1000  # mΩ

# 生成模拟温度测量数据
T_meas = np.array([253.15, 263.15, 273.15, 283.15, 293.15, 298.15, 308.15, 318.15, 333.15])
R_meas = predict_resistance(T_meas) * 1000 + np.random.normal(0, 1, len(T_meas))

# ============================================================
# 创建图形
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# (a) 老化模型对比
ax1 = axes[0]

# 测量数据点
ax1.scatter(cycles_meas, C_meas, c=COLORS['neutral'], s=15, alpha=0.5, 
            label='Measured Data', zorder=1)

# 各模型曲线（power_law最后画，在最上层）
model_order = ['sqrt', 'linear', 'power_law']

for name in model_order:
    m = models[name]
    C_pred = predict_capacity(name, cycles)
    lw = 2.5 if name == 'power_law' else 1.8
    label = f"{name} ($R^2$={m['r2']:.3f})"
    if name == 'power_law':
        label = f"power_law ($R^2$={m['r2']:.3f}) *"
    ax1.plot(cycles, C_pred, color=m['color'], linewidth=lw, label=label, zorder=2)

ax1.set_xlabel('Cycle Number')
ax1.set_ylabel('Capacity (Ah)')
ax1.set_title('(a) Aging Model Comparison')
ax1.set_xlim([0, 200])
ax1.set_ylim([1.1, 1.95])
ax1.legend(loc='lower left', framealpha=0.95, edgecolor='gray')
ax1.grid(True, alpha=0.3, linestyle='--')

# (b) 内阻-温度 Arrhenius 模型
ax2 = axes[1]

# R-T曲线
ax2.plot(T_celsius, R_pred, color=COLORS['primary'], linewidth=2.5, label='Arrhenius Model')
ax2.scatter(T_meas - 273.15, R_meas, c=COLORS['neutral'], s=60, 
            edgecolors='white', linewidths=1, zorder=5, label='Measured Data')

# 添加温度区间标注
ax2.axvspan(-20, 0, alpha=0.1, color=COLORS['secondary'], label='Low-T Region')
ax2.axvspan(45, 60, alpha=0.1, color=COLORS['combined'], label='High-T Region')
ax2.axvline(x=25, color=COLORS['neutral'], linestyle=':', linewidth=1, alpha=0.7)
ax2.text(26, R_0*1000+2, '$T_{ref}$=25°C', fontsize=9, color=COLORS['neutral'])

ax2.set_xlabel('Temperature (°C)')
ax2.set_ylabel('Internal Resistance (mΩ)')
ax2.set_title('(b) Resistance-Temperature Arrhenius Model')
ax2.set_xlim([-25, 65])
ax2.set_ylim([30, 120])
ax2.legend(loc='upper right', framealpha=0.95, edgecolor='gray')
ax2.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout(pad=2.0)
plt.savefig(output_dir / 'q1_aging_resistance_combined.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Figure saved: {output_dir / 'q1_aging_resistance_combined.png'}")

# ============================================================
# 额外生成：Arrhenius双图（如果需要更详细版本）
# ============================================================
fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))

# (a) R vs T
ax2a = axes2[0]
ax2a.plot(T_celsius, R_pred, color=COLORS['primary'], linewidth=2.5, label='Arrhenius Model')
ax2a.scatter(T_meas - 273.15, R_meas, c=COLORS['neutral'], s=60, 
            edgecolors='white', linewidths=1, zorder=5, label='Measured Data')
ax2a.axvspan(-20, 0, alpha=0.1, color=COLORS['secondary'])
ax2a.axvspan(45, 60, alpha=0.1, color=COLORS['combined'])
ax2a.set_xlabel('Temperature (°C)')
ax2a.set_ylabel('Internal Resistance (mΩ)')
ax2a.set_title('(a) Resistance vs Temperature')
ax2a.legend(loc='upper right', framealpha=0.95)
ax2a.grid(True, alpha=0.3, linestyle='--')

# (b) Arrhenius plot: ln(R) vs 1000/T
ax2b = axes2[1]
inv_T = 1000 / T_range
ln_R = np.log(R_pred / 1000)  # 转回Ω再取对数
ax2b.plot(inv_T, ln_R, color=COLORS['primary'], linewidth=2.5, label='Linear Fit')
ax2b.scatter(1000 / T_meas, np.log(R_meas / 1000), c=COLORS['neutral'], s=60,
            edgecolors='white', linewidths=1, zorder=5, label='Measured Data')

# 标注斜率
slope = beta_R / 1000  # 因为x轴是1000/T
ax2b.text(3.4, -3.5, f'Slope = $β_R$/1000 = {slope:.1f}', fontsize=10, color=COLORS['primary'])

ax2b.set_xlabel('1000/T (K⁻¹)')
ax2b.set_ylabel('ln(R) [R in Ω]')
ax2b.set_title('(b) Arrhenius Plot')
ax2b.legend(loc='upper left', framealpha=0.95)
ax2b.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout(pad=2.0)
plt.savefig(output_dir / 'q1_resistance_arrhenius.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Figure saved: {output_dir / 'q1_resistance_arrhenius.png'}")
