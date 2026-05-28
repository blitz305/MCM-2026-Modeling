#!/usr/bin/env python3
"""
功耗模型外部验证

建模数据: AndroWatts (实验室受控测试)
验证数据: Tour de France (真实移动场景)

验证方法:
1. 使用AndroWatts拟合的功耗参数
2. 用Tour de France的CPU、屏幕、GPU数据预测功耗
3. 与Tour de France测量的实际功耗对比
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os

# 路径配置
TOUR_PATH = Path("E:/MCM/新数据/Tour_de_France_Data/Mesures_data_paper1_01_Avril2020")
OUTPUT_PATH = Path("E:/MCM/output/external_validation")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ===== AndroWatts拟合的功耗模型参数 =====
# 来源: Q1模型建立
P_BASE = 200      # mW, 基础功耗
K_SCREEN = 18     # mW/%, 屏幕亮度系数 (亮度0-100)
K_CPU = 36        # mW/%, CPU占用系数
K_GPU = 42        # mW/%, GPU占用系数
K_WIFI = 50       # mW, WiFi功耗
K_CELLULAR = 200  # mW, 蜂窝网络功耗


def predict_power(cpu_load, brightness, gpu_load=0, mobile_data=0):
    """
    使用AndroWatts参数预测功耗
    
    Args:
        cpu_load: CPU负载 (0-100%)
        brightness: 屏幕亮度 (0-255, 将转换为0-100%)
        gpu_load: GPU负载 (0-100%)
        mobile_data: 移动数据状态 (0/1)
    
    Returns:
        预测功耗 (mW)
    """
    # 亮度转换: 0-255 -> 0-100%
    brightness_pct = brightness / 255 * 100
    
    P = P_BASE
    P += K_CPU * cpu_load
    P += K_SCREEN * brightness_pct
    P += K_GPU * gpu_load
    P += K_WIFI  # 假设WiFi始终开启
    if mobile_data:
        P += K_CELLULAR
    
    return P


def parse_tour_data(filepath):
    """解析Tour de France数据文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 解析元数据
    metadata = lines[1].strip()
    
    # 列索引 (基于重新分析的正确索引)
    # 数据格式: Time, Value, Time, Value, ... 交替排列
    COL_CPU1_LOAD = 3       # CPU1 Load [%]
    COL_CPU2_LOAD = 11      # CPU2 Load [%]
    COL_CPU3_LOAD = 15      # CPU3 Load [%]
    COL_CPU4_LOAD = 21      # CPU4 Load [%]
    COL_BRIGHTNESS = 17     # Screen Brightness (0-255)
    COL_GPU_LOAD = 31       # GPU Load [%]
    COL_POWER_RAW = 23      # Battery Power* [uW]
    COL_MOBILE = 5          # Mobile Data State
    COL_BATTERY_PCT = 25    # Battery Remaining [%]
    
    # 解析数据行
    data = []
    for line in lines[4:]:  # 跳过头部
        parts = line.strip().split(',')
        if len(parts) < 35:
            continue
        
        try:
            # 获取4个CPU核心的负载并取平均
            cpu1 = float(parts[COL_CPU1_LOAD]) if parts[COL_CPU1_LOAD] and float(parts[COL_CPU1_LOAD]) <= 100 else 0
            cpu2 = float(parts[COL_CPU2_LOAD]) if parts[COL_CPU2_LOAD] and float(parts[COL_CPU2_LOAD]) <= 100 else 0
            cpu3 = float(parts[COL_CPU3_LOAD]) if parts[COL_CPU3_LOAD] and float(parts[COL_CPU3_LOAD]) <= 100 else 0
            cpu4 = float(parts[COL_CPU4_LOAD]) if parts[COL_CPU4_LOAD] and float(parts[COL_CPU4_LOAD]) <= 100 else 0
            avg_cpu_load = (cpu1 + cpu2 + cpu3 + cpu4) / 4
            
            brightness = float(parts[COL_BRIGHTNESS]) if parts[COL_BRIGHTNESS] else 0
            brightness = min(brightness, 255)  # 截断到255
            
            gpu_load = float(parts[COL_GPU_LOAD]) if parts[COL_GPU_LOAD] and float(parts[COL_GPU_LOAD]) <= 100 else 0
            
            power_mw = float(parts[COL_POWER_RAW]) / 1000  # uW -> mW
            
            mobile_data = int(float(parts[COL_MOBILE])) if parts[COL_MOBILE] else 0
            battery_pct = float(parts[COL_BATTERY_PCT]) if parts[COL_BATTERY_PCT] else np.nan
            
            row = {
                'cpu_load': avg_cpu_load,
                'brightness': brightness,
                'gpu_load': gpu_load,
                'power_measured': power_mw,
                'mobile_data': mobile_data,
                'battery_pct': battery_pct,
            }
            
            # 过滤异常值
            if 0 <= row['cpu_load'] <= 100 and 10 < row['power_measured'] < 10000:
                data.append(row)
        except (ValueError, IndexError):
            continue
    
    return pd.DataFrame(data), metadata


def validate_power_model():
    """执行功耗模型外部验证"""
    print("=" * 60)
    print("功耗模型外部验证")
    print("建模数据: AndroWatts | 验证数据: Tour de France")
    print("=" * 60)
    
    # 收集所有场景的数据
    all_results = []
    scenario_stats = []
    
    scenarios = ['LVFF', 'LVVF', 'NFF', 'NVF']
    
    for scenario in scenarios:
        scenario_path = TOUR_PATH / scenario
        if not scenario_path.exists():
            continue
        
        files = [f for f in os.listdir(scenario_path) 
                 if f.endswith('.csv') and '_info' not in f]
        
        for filename in files:
            filepath = scenario_path / filename
            try:
                df, metadata = parse_tour_data(filepath)
                
                if len(df) < 100:  # 跳过数据太少的文件
                    continue
                
                # 预测功耗
                df['power_predicted'] = df.apply(
                    lambda row: predict_power(
                        row['cpu_load'], 
                        row['brightness'],
                        row['gpu_load'],
                        row['mobile_data']
                    ), axis=1
                )
                
                # 计算误差
                df['error'] = df['power_predicted'] - df['power_measured']
                df['error_pct'] = df['error'] / df['power_measured'] * 100
                
                # 统计
                mae = np.abs(df['error']).mean()
                rmse = np.sqrt((df['error'] ** 2).mean())
                mape = np.abs(df['error_pct']).mean()
                r2 = 1 - (df['error'] ** 2).sum() / ((df['power_measured'] - df['power_measured'].mean()) ** 2).sum()
                
                scenario_stats.append({
                    'scenario': scenario,
                    'file': filename,
                    'n_samples': len(df),
                    'mae': mae,
                    'rmse': rmse,
                    'mape': mape,
                    'r2': r2,
                    'mean_measured': df['power_measured'].mean(),
                    'mean_predicted': df['power_predicted'].mean(),
                })
                
                # 存储数据用于绘图
                df['scenario'] = scenario
                df['file'] = filename
                all_results.append(df)
                
            except Exception as e:
                print(f"  跳过 {filename}: {e}")
    
    if not all_results:
        print("没有成功解析的数据！")
        return
    
    # 合并所有数据
    all_df = pd.concat(all_results, ignore_index=True)
    stats_df = pd.DataFrame(scenario_stats)
    
    # 打印结果
    print(f"\n【验证结果汇总】")
    print(f"  总样本数: {len(all_df)}")
    print(f"  文件数: {len(stats_df)}")
    
    print(f"\n【按场景统计】")
    for scenario in scenarios:
        s_df = stats_df[stats_df['scenario'] == scenario]
        if len(s_df) > 0:
            print(f"  {scenario}:")
            print(f"    文件数: {len(s_df)}")
            print(f"    平均MAE: {s_df['mae'].mean():.1f} mW")
            print(f"    平均MAPE: {s_df['mape'].mean():.1f}%")
            print(f"    平均R²: {s_df['r2'].mean():.3f}")
    
    # 整体统计
    overall_mae = np.abs(all_df['error']).mean()
    overall_rmse = np.sqrt((all_df['error'] ** 2).mean())
    overall_mape = np.abs(all_df['error_pct']).mean()
    overall_r2 = 1 - (all_df['error'] ** 2).sum() / ((all_df['power_measured'] - all_df['power_measured'].mean()) ** 2).sum()
    
    print(f"\n【整体验证指标】")
    print(f"  MAE: {overall_mae:.1f} mW")
    print(f"  RMSE: {overall_rmse:.1f} mW")
    print(f"  MAPE: {overall_mape:.1f}%")
    print(f"  R²: {overall_r2:.4f}")
    
    # 绘制验证图
    plot_validation_results(all_df, stats_df, overall_mae, overall_mape, overall_r2)
    
    # 保存结果
    stats_df.to_csv(OUTPUT_PATH / 'power_model_validation_stats.csv', index=False)
    print(f"\n结果已保存到: {OUTPUT_PATH}")
    
    return all_df, stats_df


def plot_validation_results(all_df, stats_df, mae, mape, r2):
    """绘制验证结果图"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 预测vs实测散点图
    ax1 = axes[0, 0]
    sample = all_df.sample(min(5000, len(all_df)))  # 采样避免过多点
    
    colors = {'LVFF': 'blue', 'LVVF': 'green', 'NFF': 'red', 'NVF': 'orange'}
    for scenario in colors:
        s_df = sample[sample['scenario'] == scenario]
        if len(s_df) > 0:
            ax1.scatter(s_df['power_measured'], s_df['power_predicted'], 
                       alpha=0.3, s=10, c=colors[scenario], label=scenario)
    
    # 添加对角线
    max_val = max(sample['power_measured'].max(), sample['power_predicted'].max())
    ax1.plot([0, max_val], [0, max_val], 'k--', linewidth=2, label='Perfect prediction')
    
    ax1.set_xlabel('Measured Power (mW)', fontsize=11)
    ax1.set_ylabel('Predicted Power (mW)', fontsize=11)
    ax1.set_title(f'Power Model Validation\n(MAE={mae:.1f}mW, MAPE={mape:.1f}%, R²={r2:.3f})', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. 误差分布直方图
    ax2 = axes[0, 1]
    errors = all_df['error'].clip(-500, 500)  # 裁剪极端值
    ax2.hist(errors, bins=50, color='steelblue', edgecolor='white', alpha=0.7)
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax2.axvline(x=errors.mean(), color='green', linestyle='-', linewidth=2, 
                label=f'Mean error: {errors.mean():.1f} mW')
    ax2.set_xlabel('Prediction Error (mW)', fontsize=11)
    ax2.set_ylabel('Frequency', fontsize=11)
    ax2.set_title('Error Distribution', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    
    # 3. 按场景的MAPE箱线图
    ax3 = axes[1, 0]
    scenario_mapes = []
    labels = []
    for scenario in ['LVFF', 'LVVF', 'NFF', 'NVF']:
        s_df = all_df[all_df['scenario'] == scenario]
        if len(s_df) > 0:
            mapes = s_df['error_pct'].abs().clip(0, 100)
            scenario_mapes.append(mapes)
            labels.append(f"{scenario}\n(n={len(s_df)})")
    
    bp = ax3.boxplot(scenario_mapes, labels=labels, patch_artist=True)
    colors_list = ['lightblue', 'lightgreen', 'lightsalmon', 'wheat']
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
    
    ax3.set_ylabel('Absolute Percentage Error (%)', fontsize=11)
    ax3.set_title('MAPE by Scenario', fontsize=12, fontweight='bold')
    ax3.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='10% threshold')
    ax3.legend(fontsize=9)
    
    # 4. 功率范围内的误差
    ax4 = axes[1, 1]
    power_bins = [0, 200, 500, 1000, 2000, 5000]
    bin_mapes = []
    bin_labels = []
    
    for i in range(len(power_bins) - 1):
        mask = (all_df['power_measured'] >= power_bins[i]) & (all_df['power_measured'] < power_bins[i+1])
        bin_df = all_df[mask]
        if len(bin_df) > 10:
            bin_mape = bin_df['error_pct'].abs().mean()
            bin_mapes.append(bin_mape)
            bin_labels.append(f"{power_bins[i]}-{power_bins[i+1]}")
    
    bars = ax4.bar(bin_labels, bin_mapes, color='steelblue', edgecolor='white')
    ax4.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='10% threshold')
    ax4.set_xlabel('Power Range (mW)', fontsize=11)
    ax4.set_ylabel('MAPE (%)', fontsize=11)
    ax4.set_title('MAPE by Power Range', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=9)
    
    # 在柱子上添加数值
    for bar, mape_val in zip(bars, bin_mapes):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{mape_val:.1f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH / 'power_model_validation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n验证图已保存: {OUTPUT_PATH / 'power_model_validation.png'}")


if __name__ == "__main__":
    validate_power_model()
