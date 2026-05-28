"""
生成 C_eff 影响因素可视化图
展示温度因子 f_T(T) 和 SOH 对有效容量的影响
"""

import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 模型参数
C_0 = 4000  # mAh 名义容量
T_ref = 298.15  # K (25°C)
T_high = 318.15  # K (45°C)
beta_T = 0.02  # 低温衰减系数

def temperature_factor(T_celsius):
    """温度因子 f_T(T)"""
    T = T_celsius + 273.15  # 转换为开尔文
    if isinstance(T, np.ndarray):
        f_T = np.ones_like(T, dtype=float)
        # 低温区：指数衰减
        low_mask = T < T_ref
        f_T[low_mask] = np.exp(-beta_T * (T_ref - T[low_mask]))
        # 高温区：线性衰减
        high_mask = T > T_high
        f_T[high_mask] = np.maximum(0.5, 1.0 - 0.005 * (T[high_mask] - T_high))
        return f_T
    else:
        if T < T_ref:
            return np.exp(-beta_T * (T_ref - T))
        elif T <= T_high:
            return 1.0
        else:
            return max(0.5, 1.0 - 0.005 * (T - T_high))

def effective_capacity(T_celsius, SOH):
    """有效容量 C_eff = C_0 × SOH × f_T(T)"""
    return C_0 * SOH * temperature_factor(T_celsius)

# 创建图形
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ===== 子图1: 温度因子 f_T(T) =====
T_range = np.linspace(-20, 60, 200)
f_T_values = temperature_factor(T_range)

ax1 = axes[0]
ax1.plot(T_range, f_T_values, 'b-', linewidth=2.5)
ax1.axvline(x=25, color='green', linestyle='--', alpha=0.7, label='$T_{ref}$ = 25°C')
ax1.axvline(x=45, color='orange', linestyle='--', alpha=0.7, label='$T_{high}$ = 45°C')
ax1.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5)

# 标注关键点
ax1.scatter([0, 25, 45], [temperature_factor(0), 1.0, 1.0], color='red', s=80, zorder=5)
ax1.annotate(f'f_T(0°C) = {temperature_factor(0):.2f}', xy=(0, temperature_factor(0)), 
             xytext=(5, temperature_factor(0)-0.1), fontsize=10)

ax1.set_xlabel('Temperature (°C)', fontsize=12)
ax1.set_ylabel('Temperature Factor $f_T(T)$', fontsize=12)
ax1.set_title('(a) Temperature Effect on Capacity\n$f_T(T)$ = exp[-β(T_{ref}-T)] for T < 25°C', fontsize=11)
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0.4, 1.1)

# ===== 子图2: SOH对容量的影响 =====
SOH_range = np.linspace(0.6, 1.0, 100)
C_eff_25C = C_0 * SOH_range * 1.0  # 25°C时 f_T = 1

ax2 = axes[1]
ax2.plot(SOH_range * 100, C_eff_25C, 'g-', linewidth=2.5)
ax2.axhline(y=C_0 * 0.8, color='orange', linestyle='--', alpha=0.7, label='EOL threshold (80% SOH)')
ax2.axvline(x=80, color='orange', linestyle='--', alpha=0.7)

# 标注
ax2.scatter([100, 80, 70], [4000, 3200, 2800], color='red', s=80, zorder=5)
ax2.annotate('New battery\n4000 mAh', xy=(100, 4000), xytext=(85, 3800), fontsize=10,
             arrowprops=dict(arrowstyle='->', color='gray'))
ax2.annotate('EOL: 3200 mAh', xy=(80, 3200), xytext=(65, 3400), fontsize=10,
             arrowprops=dict(arrowstyle='->', color='gray'))

ax2.set_xlabel('State of Health SOH (%)', fontsize=12)
ax2.set_ylabel('Effective Capacity $C_{eff}$ (mAh)', fontsize=12)
ax2.set_title('(b) Aging Effect on Capacity\n$C_{eff}$ = $C_0$ × SOH (at 25°C)', fontsize=11)
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)
ax2.set_xlim(60, 105)
ax2.set_ylim(2200, 4200)

# ===== 子图3: 温度×SOH综合效应热力图 =====
T_grid = np.linspace(-10, 50, 60)
SOH_grid = np.linspace(0.7, 1.0, 40)
T_mesh, SOH_mesh = np.meshgrid(T_grid, SOH_grid)

# 计算C_eff网格
C_eff_mesh = np.zeros_like(T_mesh)
for i in range(T_mesh.shape[0]):
    for j in range(T_mesh.shape[1]):
        C_eff_mesh[i, j] = effective_capacity(T_mesh[i, j], SOH_mesh[i, j])

ax3 = axes[2]
contour = ax3.contourf(T_grid, SOH_grid * 100, C_eff_mesh, levels=20, cmap='RdYlGn')
cbar = plt.colorbar(contour, ax=ax3)
cbar.set_label('$C_{eff}$ (mAh)', fontsize=11)

# 添加等高线
contour_lines = ax3.contour(T_grid, SOH_grid * 100, C_eff_mesh, levels=[2800, 3200, 3600, 4000], 
                            colors='black', linewidths=1)
ax3.clabel(contour_lines, inline=True, fontsize=9, fmt='%d mAh')

# 标注典型工况点
ax3.scatter([25], [100], color='white', s=100, marker='*', edgecolor='black', linewidth=1.5, zorder=5)
ax3.annotate('Ideal\n(25°C, 100%)', xy=(25, 100), xytext=(30, 95), fontsize=9, color='black')

ax3.scatter([0], [80], color='red', s=80, marker='o', edgecolor='white', linewidth=1.5, zorder=5)
ax3.annotate('Worst case\n(0°C, 80%)', xy=(0, 80), xytext=(-8, 75), fontsize=9, color='red')

ax3.set_xlabel('Temperature (°C)', fontsize=12)
ax3.set_ylabel('State of Health SOH (%)', fontsize=12)
ax3.set_title('(c) Combined Effect: T × SOH → $C_{eff}$\n$C_{eff}$ = $C_0$ × SOH × $f_T$(T)', fontsize=11)

plt.tight_layout()
plt.savefig('results/ceff_factors.png', dpi=150, bbox_inches='tight')
print("Saved: results/ceff_factors.png")

# 打印关键数据点
print("\n=== 关键数据点 ===")
print(f"理想条件 (25°C, SOH=100%): C_eff = {effective_capacity(25, 1.0):.0f} mAh")
print(f"轻度老化 (25°C, SOH=90%):  C_eff = {effective_capacity(25, 0.9):.0f} mAh")
print(f"EOL电池 (25°C, SOH=80%):   C_eff = {effective_capacity(25, 0.8):.0f} mAh")
print(f"低温新电池 (0°C, SOH=100%): C_eff = {effective_capacity(0, 1.0):.0f} mAh")
print(f"低温老电池 (0°C, SOH=80%):  C_eff = {effective_capacity(0, 0.8):.0f} mAh")
print(f"极端条件 (-10°C, SOH=70%): C_eff = {effective_capacity(-10, 0.7):.0f} mAh")

plt.show()
