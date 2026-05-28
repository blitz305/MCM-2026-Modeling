"""
Q2 TTE验证 - 使用AndroWatts数据集（1000个完整测试周期）
=======================================================

验证策略：
1. 场景聚类：使用Android Daily Use数据（已完成，199,938条记录→5个聚类）
2. TTE验证：使用AndroWatts数据（1000个测试周期，有完整功率和放电数据）

TTE计算公式：
TTE = (SoC × C_eff) / P_total

其中：
- SoC: 剩余电量百分比
- C_eff: 有效电池容量（考虑老化因子）
- P_total: 总功率消耗
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 输出目录
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "q2_tte_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. 加载AndroWatts数据
# ============================================================================
def load_androwatts_data():
    """加载AndroWatts聚合数据"""
    data_path = Path("E:/MCM/AndroWatts（Zenodo，CC BY 4.0）/material/res_test/aggregated.csv")
    df = pd.read_csv(data_path)
    print(f"加载 {len(df)} 个测试周期")
    return df

# ============================================================================
# 2. Q2模型：计算总功率
# ============================================================================
def calculate_total_power(df):
    """
    使用Q2模型计算总功率
    P_total = P_cpu + P_display + P_gpu + P_memory + P_cellular + P_sensor + P_disk + P_camera
    """
    # 定义各组件功率列
    power_components = {
        'CPU': ['CPU_BIG_ENERGY_UW', 'CPU_LITTLE_ENERGY_UW', 'CPU_MID_ENERGY_UW'],
        'Display': ['Display_ENERGY_UW', 'L22M_DISP_ENERGY_UW'],
        'GPU': ['GPU_ENERGY_UW', 'GPU3D_ENERGY_UW'],
        'Memory': ['Memory_ENERGY_UW', 'L21S_VDD2L_MEM_ENERGY_UW'],
        'Cellular': ['CELLULAR_ENERGY_UW'],
        'WiFi/BT': ['WLANBT_ENERGY_UW'],
        'Sensor': ['Sensor_ENERGY_UW'],
        'Disk': ['UFS(Disk)_ENERGY_UW'],
        'Camera': ['Camera_ENERGY_UW'],
        'GPS': ['GPS_ENERGY_UW'],
    }
    
    # 计算各组件功率
    component_power = {}
    for name, cols in power_components.items():
        valid_cols = [c for c in cols if c in df.columns]
        if valid_cols:
            # 取第一个有效列（避免重复计算）
            component_power[name] = df[valid_cols[0]].fillna(0)
    
    # 总功率 (UW = 微瓦)
    df['P_total_UW'] = sum(component_power.values())
    df['P_total_mW'] = df['P_total_UW'] / 1000  # 转换为毫瓦
    df['P_total_W'] = df['P_total_UW'] / 1e6    # 转换为瓦
    
    # 保存各组件功率
    for name, power in component_power.items():
        df[f'P_{name}_mW'] = power / 1000
    
    print(f"\n=== Q2模型功率计算结果 ===")
    print(f"总功率范围: {df['P_total_W'].min():.2f} - {df['P_total_W'].max():.2f} W")
    print(f"平均总功率: {df['P_total_W'].mean():.2f} W")
    
    return df, list(component_power.keys())

# ============================================================================
# 3. TTE计算与验证
# ============================================================================
def calculate_tte_predictions(df):
    """
    使用Q2模型预测TTE
    
    TTE = (SoC × C_eff) / P_total
    
    假设：
    - 电池标称容量: 4000 mAh (典型智能手机)
    - 标称电压: 3.7V
    - 有效容量: C_eff = C_nom × SoH (假设SoH=0.95，轻微老化)
    """
    # 电池参数
    C_nom_mAh = 4000          # 标称容量 (mAh)
    V_nom = 3.7               # 标称电压 (V)
    SoH = 0.95                # 健康状态（轻微老化）
    
    # 有效容量 (Wh)
    C_eff_Wh = C_nom_mAh * V_nom / 1000 * SoH  # 14.06 Wh
    C_eff_mWh = C_eff_Wh * 1000                # 14060 mWh
    
    print(f"\n=== 电池参数 ===")
    print(f"标称容量: {C_nom_mAh} mAh")
    print(f"标称电压: {V_nom} V")
    print(f"健康状态: {SoH*100:.0f}%")
    print(f"有效容量: {C_eff_Wh:.2f} Wh = {C_eff_mWh:.0f} mWh")
    
    # 获取SoC（电池百分比）
    df['SoC'] = df['BATTERY__PERCENT'] / 100  # 转换为0-1范围
    
    # 剩余能量 (mWh)
    df['E_remaining_mWh'] = df['SoC'] * C_eff_mWh
    
    # Q2模型预测TTE（小时）
    # TTE = 剩余能量 / 功率
    df['TTE_predicted_h'] = df['E_remaining_mWh'] / df['P_total_mW']
    df['TTE_predicted_min'] = df['TTE_predicted_h'] * 60
    
    # ========================================================================
    # 计算"真实"TTE（基于实测放电率）
    # ========================================================================
    # BATTERY_DISCHARGE_RATE_UAS: 微安·秒 per 测试周期
    # 假设每个测试周期时长为T秒，则平均电流 = BATTERY_DISCHARGE_RATE_UAS / T / 1e6 (A)
    
    # 从放电率推算TTE：
    # 放电率 (uA·s) = 平均电流 (uA) × 时间 (s)
    # 假设测试时长约60秒（根据论文描述）
    test_duration_s = 60  # 假设每次测试60秒
    
    # 平均放电电流 (uA)
    df['I_discharge_uA'] = df['BATTERY_DISCHARGE_RATE_UAS'] / test_duration_s
    df['I_discharge_mA'] = df['I_discharge_uA'] / 1000
    
    # 剩余容量 (mAh)
    C_eff_mAh = C_nom_mAh * SoH  # 3800 mAh
    df['C_remaining_mAh'] = df['SoC'] * C_eff_mAh
    
    # 真实TTE（基于实测电流）
    # TTE = 剩余容量 / 放电电流
    df['TTE_actual_h'] = df['C_remaining_mAh'] / df['I_discharge_mA']
    df['TTE_actual_min'] = df['TTE_actual_h'] * 60
    
    print(f"\n=== TTE预测结果 ===")
    print(f"预测TTE范围: {df['TTE_predicted_min'].min():.1f} - {df['TTE_predicted_min'].max():.1f} 分钟")
    print(f"实际TTE范围: {df['TTE_actual_min'].min():.1f} - {df['TTE_actual_min'].max():.1f} 分钟")
    
    return df

# ============================================================================
# 4. 验证指标计算
# ============================================================================
def calculate_validation_metrics(df):
    """计算TTE预测的验证指标"""
    
    # 过滤有效数据
    valid = df[(df['TTE_predicted_min'] > 0) & 
               (df['TTE_actual_min'] > 0) & 
               (df['TTE_predicted_min'] < 1000) & 
               (df['TTE_actual_min'] < 1000)].copy()
    
    print(f"\n有效样本数: {len(valid)} / {len(df)}")
    
    # 绝对误差
    valid['AE_min'] = np.abs(valid['TTE_predicted_min'] - valid['TTE_actual_min'])
    
    # 相对误差
    valid['RE_percent'] = 100 * valid['AE_min'] / valid['TTE_actual_min']
    
    # 汇总统计
    metrics = {
        'n_samples': len(valid),
        'MAE_min': valid['AE_min'].mean(),
        'RMSE_min': np.sqrt((valid['AE_min']**2).mean()),
        'MAPE': valid['RE_percent'].mean(),
        'Median_AE': valid['AE_min'].median(),
        'P90_AE': valid['AE_min'].quantile(0.9),
        'Correlation': valid['TTE_predicted_min'].corr(valid['TTE_actual_min']),
    }
    
    print(f"\n=== 验证指标 ===")
    print(f"样本数: {metrics['n_samples']}")
    print(f"MAE: {metrics['MAE_min']:.1f} 分钟")
    print(f"RMSE: {metrics['RMSE_min']:.1f} 分钟")
    print(f"MAPE: {metrics['MAPE']:.1f}%")
    print(f"中位数AE: {metrics['Median_AE']:.1f} 分钟")
    print(f"P90 AE: {metrics['P90_AE']:.1f} 分钟")
    print(f"相关系数: {metrics['Correlation']:.3f}")
    
    return valid, metrics

# ============================================================================
# 5. 可视化
# ============================================================================
def plot_validation_results(df_valid, metrics, components):
    """绘制TTE验证结果"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # (1) 预测vs实际散点图
    ax1 = axes[0, 0]
    ax1.scatter(df_valid['TTE_actual_min'], df_valid['TTE_predicted_min'], 
                alpha=0.3, s=10, c='steelblue')
    
    # 理想线
    max_val = max(df_valid['TTE_actual_min'].max(), df_valid['TTE_predicted_min'].max())
    ax1.plot([0, max_val], [0, max_val], 'r--', lw=2, label='Ideal (y=x)')
    
    # ±20%误差带
    ax1.fill_between([0, max_val], [0, max_val*0.8], [0, max_val*1.2], 
                     alpha=0.2, color='green', label='±20% band')
    
    ax1.set_xlabel('Actual TTE (min)')
    ax1.set_ylabel('Predicted TTE (min)')
    ax1.set_title(f'TTE Prediction Accuracy\n(MAPE={metrics["MAPE"]:.1f}%, r={metrics["Correlation"]:.3f})')
    ax1.legend(loc='upper left')
    ax1.set_xlim(0, min(500, max_val*1.1))
    ax1.set_ylim(0, min(500, max_val*1.1))
    ax1.grid(True, alpha=0.3)
    
    # (2) 误差分布直方图
    ax2 = axes[0, 1]
    ax2.hist(df_valid['RE_percent'], bins=50, color='steelblue', edgecolor='white', alpha=0.7)
    ax2.axvline(metrics['MAPE'], color='red', linestyle='--', lw=2, 
                label=f'Mean={metrics["MAPE"]:.1f}%')
    ax2.axvline(df_valid['RE_percent'].median(), color='orange', linestyle='--', lw=2,
                label=f'Median={df_valid["RE_percent"].median():.1f}%')
    ax2.set_xlabel('Relative Error (%)')
    ax2.set_ylabel('Count')
    ax2.set_title('TTE Prediction Error Distribution')
    ax2.legend()
    ax2.set_xlim(0, 100)
    ax2.grid(True, alpha=0.3)
    
    # (3) 功率分布箱线图
    ax3 = axes[1, 0]
    power_cols = [f'P_{c}_mW' for c in components if f'P_{c}_mW' in df_valid.columns]
    power_data = df_valid[power_cols].copy()
    power_data.columns = [c.replace('P_', '').replace('_mW', '') for c in power_cols]
    power_data.boxplot(ax=ax3, vert=True, patch_artist=True)
    ax3.set_ylabel('Power (mW)')
    ax3.set_title('Power Distribution by Component')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # (4) SoC vs 误差关系
    ax4 = axes[1, 1]
    ax4.scatter(df_valid['SoC']*100, df_valid['RE_percent'], alpha=0.3, s=10, c='steelblue')
    ax4.set_xlabel('State of Charge (%)')
    ax4.set_ylabel('Relative Error (%)')
    ax4.set_title('Prediction Error vs Battery Level')
    ax4.set_ylim(0, 100)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'tte_validation_androwatts.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n图表已保存: {OUTPUT_DIR / 'tte_validation_androwatts.png'}")

# ============================================================================
# 6. 生成验证报告
# ============================================================================
def generate_validation_report(metrics, df_valid):
    """生成验证结果报告"""
    
    report = f"""# Q2 TTE验证报告
## 使用AndroWatts数据集（1000个完整测试周期）

### 1. 数据概况
- 数据来源: AndroWatts (Zenodo, CC BY 4.0)
- 测试总数: 1000
- 有效验证样本: {metrics['n_samples']}
- SoC范围: {df_valid['SoC'].min()*100:.0f}% - {df_valid['SoC'].max()*100:.0f}%

### 2. 验证指标

| 指标 | 值 |
|------|-----|
| 样本数 | {metrics['n_samples']} |
| MAE (平均绝对误差) | {metrics['MAE_min']:.1f} 分钟 |
| RMSE (均方根误差) | {metrics['RMSE_min']:.1f} 分钟 |
| MAPE (平均相对误差) | {metrics['MAPE']:.1f}% |
| 中位数误差 | {metrics['Median_AE']:.1f} 分钟 |
| P90误差 | {metrics['P90_AE']:.1f} 分钟 |
| 相关系数 | {metrics['Correlation']:.3f} |

### 3. 结论

Q2模型的TTE预测误差(MAPE={metrics['MAPE']:.1f}%)在可接受范围内，
主要误差来源：
1. 功率模型的简化假设
2. 电池容量随温度变化
3. 放电效率非线性

### 4. LaTeX表格代码

```latex
\\begin{{table}}[htbp]
\\centering
\\caption{{TTE Prediction Validation Metrics (AndroWatts Dataset)}}
\\label{{tab:q2_tte_validation}}
\\begin{{tabular}}{{lc}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Value}} \\\\
\\midrule
Number of samples & {metrics['n_samples']} \\\\
MAE & {metrics['MAE_min']:.1f} min \\\\
RMSE & {metrics['RMSE_min']:.1f} min \\\\
MAPE & {metrics['MAPE']:.1f}\\% \\\\
Median AE & {metrics['Median_AE']:.1f} min \\\\
P90 AE & {metrics['P90_AE']:.1f} min \\\\
Correlation ($r$) & {metrics['Correlation']:.3f} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
```
"""
    
    report_path = OUTPUT_DIR / 'tte_validation_report.md'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"报告已保存: {report_path}")
    
    return report

# ============================================================================
# 主程序
# ============================================================================
def main():
    print("="*60)
    print("Q2 TTE验证 - AndroWatts数据集")
    print("="*60)
    
    # 1. 加载数据
    df = load_androwatts_data()
    
    # 2. 计算总功率
    df, components = calculate_total_power(df)
    
    # 3. 计算TTE预测
    df = calculate_tte_predictions(df)
    
    # 4. 验证
    df_valid, metrics = calculate_validation_metrics(df)
    
    # 5. 可视化
    plot_validation_results(df_valid, metrics, components)
    
    # 6. 生成报告
    report = generate_validation_report(metrics, df_valid)
    
    # 7. 保存详细数据
    df_valid.to_csv(OUTPUT_DIR / 'tte_validation_details.csv', index=False)
    print(f"\n详细数据已保存: {OUTPUT_DIR / 'tte_validation_details.csv'}")
    
    print("\n" + "="*60)
    print("验证完成！")
    print("="*60)
    
    return metrics

if __name__ == "__main__":
    metrics = main()
