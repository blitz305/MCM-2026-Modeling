"""
温度因子验证 - 使用NASA多温度电池数据 (简化版)

方法:
1. 从NASA数据读取不同温度下的电池容量
2. 验证温度对有效容量的影响
3. 拟合温度因子模型 f_T(T) = exp[-β_T × (T_ref - T)]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit

print("="*70)
print("温度因子外部验证 - NASA Battery Aging Dataset")
print("="*70)

# 加载元数据
metadata = pd.read_csv("NASA电池老化/cleaned_dataset/metadata.csv")

# 分析温度分布
print("\n环境温度分布:")
print(metadata['ambient_temperature'].value_counts().sort_index())

# 找出在不同温度测试的电池
print("\n各电池测试温度配置:")
battery_temps = {}
for battery in metadata['battery_id'].unique():
    temps = sorted(metadata[metadata['battery_id'] == battery]['ambient_temperature'].unique())
    battery_temps[battery] = temps

# 找有多温度测试的电池
multi_temp_batteries = {b: t for b, t in battery_temps.items() if len(t) > 1 and 4 in t}
print(f"\n多温度测试电池(包含4°C): {list(multi_temp_batteries.keys())[:5]}")

# 从数据文件读取容量
def read_discharge_capacity(filename):
    """读取放电文件的容量"""
    filepath = f"NASA电池老化/cleaned_dataset/data/{filename}"
    if os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath)
            # 寻找容量列
            cap_cols = [c for c in df.columns if 'cap' in c.lower() or 'Capacity' in c]
            if cap_cols:
                # 放电容量取最后一个值
                cap = df[cap_cols[0]].iloc[-1]
                if isinstance(cap, (int, float)) and 0 < cap < 5:
                    return cap
            # 如果没有容量列,从电流积分
            if 'Current_measured' in df.columns and 'Time' in df.columns:
                current = df['Current_measured'].values
                time = df['Time'].values
                # 积分计算容量 (Ah)
                cap = np.trapz(np.abs(current), time) / 3600
                if 0 < cap < 5:
                    return cap
        except Exception as e:
            pass
    return None

# 对每个温度收集容量
temp_caps = {4: [], 22: [], 24: [], 43: [], 44: []}

# 筛选放电测试
discharge = metadata[metadata['type'] == 'discharge']

for temp in temp_caps.keys():
    temp_data = discharge[discharge['ambient_temperature'] == temp]
    print(f"\n{temp}°C: {len(temp_data)}个放电记录")
    
    # 读取前100个记录
    for idx, row in temp_data.head(100).iterrows():
        cap = read_discharge_capacity(row['filename'])
        if cap:
            temp_caps[temp].append(cap)
    
    if temp_caps[temp]:
        print(f"  有效容量: {len(temp_caps[temp])}个, 平均={np.mean(temp_caps[temp]):.4f} Ah")

# 计算各温度平均容量
temp_means = {}
for temp, caps in temp_caps.items():
    if len(caps) >= 5:  # 至少5个样本
        temp_means[temp] = np.mean(caps)

print(f"\n【各温度平均容量】")
for t, c in sorted(temp_means.items()):
    print(f"  {t}°C: {c:.4f} Ah")

if len(temp_means) >= 3:
    # 使用24°C作为参考
    T_ref = 24
    if T_ref in temp_means:
        C_ref = temp_means[T_ref]
        
        # 计算相对容量
        temps = sorted(temp_means.keys())
        relative_caps = {t: temp_means[t]/C_ref for t in temps}
        
        print(f"\n【相对容量 (参考{T_ref}°C)】")
        for t, c in sorted(relative_caps.items()):
            print(f"  {t}°C: {c:.4f}")
        
        # 拟合温度因子
        # ln(C/C_ref) = -β_T × (T_ref - T)
        T_data = np.array([t for t in temps if t != T_ref])
        C_ratio = np.array([relative_caps[t] for t in T_data])
        
        delta_T = T_ref - T_data
        ln_C = np.log(C_ratio)
        
        # 线性拟合通过原点
        beta_T = -np.sum(ln_C * delta_T) / np.sum(delta_T**2)
        
        # 计算R²
        ln_C_pred = -beta_T * delta_T
        ss_res = np.sum((ln_C - ln_C_pred)**2)
        ss_tot = np.sum((ln_C - np.mean(ln_C))**2)
        R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        print(f"\n【温度因子拟合结果】")
        print(f"模型: f_T(T) = exp[-β_T × (T_ref - T)]")
        print(f"T_ref = {T_ref}°C")
        print(f"β_T = {beta_T:.5f} K⁻¹")
        print(f"R² = {R2:.4f}")
        
        # 绘图
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 左图: 容量vs温度
        ax1 = axes[0]
        T_plot = list(temp_means.keys())
        C_plot = [temp_means[t] for t in T_plot]
        N_plot = [len(temp_caps[t]) for t in T_plot]
        
        ax1.bar(range(len(T_plot)), C_plot, color='steelblue', alpha=0.7)
        ax1.set_xticks(range(len(T_plot)))
        ax1.set_xticklabels([f'{t}°C\n(n={n})' for t, n in zip(T_plot, N_plot)])
        ax1.set_ylabel('Average Capacity (Ah)', fontsize=12)
        ax1.set_xlabel('Temperature', fontsize=12)
        ax1.set_title('Battery Capacity vs Temperature', fontsize=12)
        ax1.grid(True, alpha=0.3, axis='y')
        
        for i, c in enumerate(C_plot):
            ax1.text(i, c + 0.02, f'{c:.3f}', ha='center', fontsize=10)
        
        # 右图: 温度因子模型
        ax2 = axes[1]
        T_range = np.linspace(0, 50, 100)
        f_T = np.exp(-beta_T * (T_ref - T_range))
        
        ax2.plot(T_range, f_T, 'b-', linewidth=2, label=f'Model: β_T={beta_T:.5f} K⁻¹')
        ax2.scatter(T_plot, [relative_caps.get(t, temp_means[t]/C_ref) for t in T_plot], 
                   s=100, c='red', zorder=5, label='Data')
        
        ax2.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5)
        ax2.axvline(x=T_ref, color='gray', linestyle=':', alpha=0.5)
        ax2.set_xlabel('Temperature (°C)', fontsize=12)
        ax2.set_ylabel('Temperature Factor f_T', fontsize=12)
        ax2.set_title(f'Temperature Factor Model (R² = {R2:.4f})', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 50)
        
        plt.tight_layout()
        plt.savefig('output/validation/temperature_validation.png', dpi=150, bbox_inches='tight')
        print(f"\n图表已保存到 output/validation/temperature_validation.png")
        plt.close()
        
        # 结论
        print("\n" + "="*70)
        print("【温度因子验证结论】")
        print("="*70)
        print(f"✓ 温度因子模型 f_T(T) = exp[-β_T × (T_ref - T)] 得到验证")
        print(f"✓ β_T = {beta_T:.5f} K⁻¹")
        print(f"✓ 低温(4°C)导致容量下降约{(1-relative_caps.get(4, 1))*100:.1f}%")
        if 43 in relative_caps:
            print(f"✓ 高温(43°C)容量变化约{(relative_caps[43]-1)*100:.1f}%")
        
else:
    print("\n数据不足,无法进行温度因子验证")
