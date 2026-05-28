#!/usr/bin/env python3
"""
Generate Impact Factors Figure for Q2

基于TTE公式计算各因素对续航的影响量化：
TTE = (SOC_0 * C_eff * V_nom) / P_total

数据来源：
- 功耗参数：Q1 AndroWatts拟合结果 (表2)
- 温度因子：Q1 公式 f_T(T) = exp[-β_T(T_ref - T)]
- 基准场景：Light场景 (K-means聚类结果)
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# ===== Q1 功耗模型参数 (来自AndroWatts拟合) =====
P_BASE = 200      # mW, 基础功耗
K_SCREEN = 18     # mW/%, 屏幕亮度系数
K_CPU = 36        # mW/%, CPU占用系数
K_GPU = 42        # mW/%, GPU占用系数
K_WIFI = 50       # mW, WiFi功耗
K_GPS = 80        # mW, GPS功耗

# ===== 电池参数 =====
C_0 = 4000        # mAh, 名义容量
V_NOM = 3.7       # V, 标称电压
SOC_0 = 1.0       # 初始SOC = 100%

# ===== 温度因子参数 =====
BETA_T = 0.02     # K^-1, 低温容量衰减系数
GAMMA_T = 0.015   # K^-1, 高温线性折减系数 (55°C时f_T≈0.85, 即-15%)
T_REF = 298.15    # K (25°C)
T_HIGH = 318.15   # K (45°C)


def calculate_power(cpu_pct, brightness_pct, gpu_pct, wifi_on=True, gps_on=False):
    """计算总功耗 (mW)"""
    P = P_BASE
    P += K_SCREEN * brightness_pct
    P += K_CPU * cpu_pct
    P += K_GPU * gpu_pct
    if wifi_on:
        P += K_WIFI
    if gps_on:
        P += K_GPS
    return P


def calculate_f_T(T_celsius):
    """
    计算温度因子 (公式\ref{eq:q1_fT})
    - T < 25°C: f_T = exp[-β_T(T_ref - T)]  (低温指数衰减)
    - 25°C ≤ T ≤ 45°C: f_T = 1.0  (常温区间)
    - T > 45°C: f_T = 1.0 - γ_T(T - T_high)  (高温线性衰减)
    """
    T = T_celsius + 273.15
    if T < T_REF:
        return np.exp(-BETA_T * (T_REF - T))
    elif T <= T_HIGH:
        return 1.0
    else:
        return 1.0 - GAMMA_T * (T - T_HIGH)


def calculate_TTE(P_total, T_celsius=25, SOH=1.0):
    """
    计算续航时间 (hours)
    TTE = (SOC_0 * C_eff * V_nom) / P_total
    C_eff = C_0 * SOH * f_T(T)
    """
    f_T = calculate_f_T(T_celsius)
    C_eff = C_0 * SOH * f_T  # mAh
    E_available = SOC_0 * C_eff * V_NOM  # mWh
    TTE = E_available / P_total  # hours
    return TTE


# ===== 基准场景：Light =====
# Light场景参数 (来自论文表3 K-means聚类)
BASE_CPU = 38         # %
BASE_BRIGHTNESS = 50  # %
BASE_GPU = 5          # % (Light场景GPU=5%)
BASE_WIFI = True
BASE_GPS = False
BASE_TEMP = 25        # °C

P_base = calculate_power(BASE_CPU, BASE_BRIGHTNESS, BASE_GPU, BASE_WIFI, BASE_GPS)
TTE_base = calculate_TTE(P_base, BASE_TEMP)

print(f"基准场景 (Light):")
print(f"  功耗: {P_base:.0f} mW")
print(f"  续航: {TTE_base:.2f} hours")
print()

# ===== 计算各因素的影响 =====
factors = []

# 1. GPU: 5% -> 83% (Light场景5%到Gaming场景83%，来自论文表3)
P_gpu83 = calculate_power(BASE_CPU, BASE_BRIGHTNESS, 83, BASE_WIFI, BASE_GPS)
TTE_gpu83 = calculate_TTE(P_gpu83, BASE_TEMP)
impact_gpu = (TTE_gpu83 - TTE_base) / TTE_base * 100
factors.append(("GPU 5%→83%", impact_gpu, "power"))

# 2. CPU: 38% -> 88% (Gaming场景的CPU负载，来自论文表3)
P_cpu88 = calculate_power(88, BASE_BRIGHTNESS, BASE_GPU, BASE_WIFI, BASE_GPS)
TTE_cpu88 = calculate_TTE(P_cpu88, BASE_TEMP)
impact_cpu = (TTE_cpu88 - TTE_base) / TTE_base * 100
factors.append(("CPU 38%→88%", impact_cpu, "power"))

# 3. 屏幕亮度: 50% -> 100%
P_screen100 = calculate_power(BASE_CPU, 100, BASE_GPU, BASE_WIFI, BASE_GPS)
TTE_screen100 = calculate_TTE(P_screen100, BASE_TEMP)
impact_screen = (TTE_screen100 - TTE_base) / TTE_base * 100
factors.append(("Screen 50%→100%", impact_screen, "power"))

# 4. 低温: 25°C -> 0°C
TTE_0C = calculate_TTE(P_base, 0)
impact_temp_0C = (TTE_0C - TTE_base) / TTE_base * 100
factors.append(("Temp 25°C→0°C", impact_temp_0C, "temp"))

# 5. 低温: 25°C -> -10°C
TTE_m10C = calculate_TTE(P_base, -10)
impact_temp_m10C = (TTE_m10C - TTE_base) / TTE_base * 100
factors.append(("Temp 25°C→-10°C", impact_temp_m10C, "temp"))

# 6. 高温: 25°C -> 55°C
TTE_55C = calculate_TTE(P_base, 55)
impact_temp_55C = (TTE_55C - TTE_base) / TTE_base * 100
factors.append(("Temp 25°C→55°C", impact_temp_55C, "temp"))

# 7. GPS: Off -> On
P_gps = calculate_power(BASE_CPU, BASE_BRIGHTNESS, BASE_GPU, BASE_WIFI, True)
TTE_gps = calculate_TTE(P_gps, BASE_TEMP)
impact_gps = (TTE_gps - TTE_base) / TTE_base * 100
factors.append(("GPS Off→On", impact_gps, "power"))

# 8. WiFi: On -> Off (关闭WiFi节省续航)
P_nowifi = calculate_power(BASE_CPU, BASE_BRIGHTNESS, BASE_GPU, False, BASE_GPS)
TTE_nowifi = calculate_TTE(P_nowifi, BASE_TEMP)
impact_wifi = (TTE_nowifi - TTE_base) / TTE_base * 100  # 关闭WiFi，续航增加
factors.append(("WiFi On→Off", impact_wifi, "power"))

# 重新排序，按影响绝对值排序
factors_sorted = sorted(factors, key=lambda x: abs(x[1]), reverse=True)

print("影响因素排序 (基于TTE公式计算):")
print("-" * 55)
print(f"{'因素':<22} | {'TTE变化':>10} | {'类型':<8}")
print("-" * 55)
for name, impact, factor_type in factors_sorted:
    type_str = "功耗(P)" if factor_type == "power" else "温度(f_T)"
    print(f"{name:<22} | {impact:>+8.1f}% | {type_str}")

# ===== 生成组合图表 =====
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ========== 左图：影响因素条形图 ==========
ax1 = axes[0]

# 只显示power类型的因素，温度因素在右图展示
factors_power = [(name, imp, ftype) for name, imp, ftype in factors_sorted if ftype == 'power']
labels = [f[0] for f in factors_power]
impacts = [f[1] for f in factors_power]
types = [f[2] for f in factors_power]

# 统一配色方案
COLOR_HIGH = '#E74C3C'      # 红色 - 高影响 (>20%)
COLOR_MEDIUM = '#E67E22'    # 橙色 - 中等影响 (5-20%)
COLOR_LOW = '#7F8C8D'       # 灰色 - 低影响 (<5%)

colors = []
for imp, ftype in zip(impacts, types):
    if abs(imp) > 20:
        colors.append(COLOR_HIGH)
    elif abs(imp) > 5:
        colors.append(COLOR_MEDIUM)
    else:
        colors.append(COLOR_LOW)

# 水平条形图
y_pos = np.arange(len(labels))
bars = ax1.barh(y_pos, impacts, color=colors, edgecolor='white', height=0.6)

# 添加数值标签
for i, (bar, imp) in enumerate(zip(bars, impacts)):
    if imp < 0:
        ax1.text(imp - 1.5, i, f'{imp:.1f}%', va='center', ha='right', 
                fontsize=9, fontweight='bold', color='black')
    else:
        ax1.text(imp + 1, i, f'+{imp:.1f}%', va='center', ha='left', 
                fontsize=9, fontweight='bold', color='black')

ax1.axvline(x=0, color='black', linewidth=0.8)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels, fontsize=10)
ax1.set_xlabel('TTE Change (%)', fontsize=11)
ax1.set_title('(a) Impact Factors on Battery Life Based on Light Scenario', fontsize=11, fontweight='bold')
ax1.invert_yaxis()
ax1.set_xlim(-65, 10)  # 扩展范围以容纳GPU -60%
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# 图例（左下角）
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=COLOR_HIGH, label='High impact (>20%)'),
    Patch(facecolor=COLOR_MEDIUM, label='Medium impact (5-20%)'),
    Patch(facecolor=COLOR_LOW, label='Low impact (<5%)')
]
ax1.legend(handles=legend_elements, loc='lower left', fontsize=8)

# ========== 右图：温度因子曲线 ==========
ax2 = axes[1]

# 统一配色
COLOR_PRIMARY = '#2E5A88'   # 深蓝 - 曲线
COLOR_SECONDARY = '#E67E22' # 橙色 - 高温阈值
COLOR_POSITIVE = '#27AE60'  # 绿色 - 参考温度
COLOR_NEUTRAL = '#7F8C8D'   # 灰色 - 数据点

# 生成温度范围
T_range = np.linspace(-20, 60, 200)
f_T_values = [calculate_f_T(T) for T in T_range]
TTE_impact = [(f - 1.0) * 100 for f in f_T_values]  # 相对于25°C的续航变化

# 绘制曲线
ax2.plot(T_range, TTE_impact, color=COLOR_PRIMARY, linewidth=2.5, label='TTE change via $f_T(T)$')
ax2.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
ax2.axvline(x=25, color=COLOR_POSITIVE, linewidth=1.5, linestyle=':', alpha=0.8, label='$T_{ref}$=25°C')
ax2.axvline(x=45, color=COLOR_SECONDARY, linewidth=1.5, linestyle=':', alpha=0.8, label='$T_{high}$=45°C')

# 标注关键点
key_temps = [-20, -10, 0, 25, 45, 55]
for T in key_temps:
    f_T = calculate_f_T(T)
    impact = (f_T - 1.0) * 100
    ax2.scatter(T, impact, s=60, c=COLOR_PRIMARY, zorder=5, edgecolors='white', linewidths=1)
    if T == 25:
        ax2.annotate(f'{T}°C\n(baseline)', xy=(T, impact), xytext=(T+3, impact+5),
                    fontsize=8, ha='left')
    elif T == 45:
        ax2.annotate(f'{T}°C\n$f_T$=1.0', xy=(T, impact), xytext=(T+3, impact+5),
                    fontsize=8, ha='left')
    elif T == -20:
        # -20°C标注放到右侧
        ax2.annotate(f'{T}°C\n{impact:.1f}%', xy=(T, impact), xytext=(T+3, impact+3),
                    fontsize=8, ha='left')
    elif T == -10:
        # -10°C标注放到左下方
        ax2.annotate(f'{T}°C\n{impact:.1f}%', xy=(T, impact), xytext=(T-8, impact-6),
                    fontsize=8, ha='left')
    elif T == 55:
        # 55°C标注放到左侧，避免与曲线重合
        ax2.annotate(f'{T}°C\n{impact:.1f}%', xy=(T, impact), xytext=(T-12, impact-5),
                    fontsize=8, ha='left')
    else:
        ax2.annotate(f'{T}°C\n{impact:.1f}%', xy=(T, impact), xytext=(T+2, impact-8),
                    fontsize=8, ha='left')

ax2.set_xlabel('Temperature (°C)', fontsize=11)
ax2.set_ylabel('TTE Change (%)', fontsize=11)
ax2.set_title('(b) Temperature Effect on Battery Life', fontsize=11, fontweight='bold')
ax2.set_xlim(-25, 65)
ax2.set_ylim(-65, 10)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(loc='lower right', fontsize=8)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# 添加温度区间标注（与图2配色一致）
ax2.axvspan(-25, 0, alpha=0.1, color=COLOR_SECONDARY)  # 低温区 - 橙色
ax2.axvspan(0, 45, alpha=0.1, color=COLOR_POSITIVE)    # 正常区 - 绿色
ax2.axvspan(45, 65, alpha=0.1, color='#E74C3C')        # 高温区 - 红色

plt.tight_layout()

# 保存
output_dir = 'output/q2_figures'
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'impact_factors.png')
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\nFigure saved to: {output_path}")

plt.close()
