# -*- coding: utf-8 -*-
"""
Q2 数据驱动场景定义与TTE验证
===============================
使用Android Daily Use Dataset (DIB2024)进行:
1. K-means聚类定义使用场景（替代主观分位数设定）
2. 从真实放电曲线计算实测TTE，验证模型预测

数据来源:
- Android Daily Use Dataset (DIB2024): 9设备×59天×秒级采样
- 电池参数: NASA Battery Aging Dataset
- 功耗参数: AndroWatts Dataset
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 数据路径配置
# ============================================================================

DATA_ROOT = Path(r"E:\MCM\新数据\android_daily_use\A dataset from the daily use of features in Android devices")
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "q2_data_driven"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# 1. 数据加载与预处理
# ============================================================================

def load_dynamic_data(sample_size: int = 100000) -> pd.DataFrame:
    """加载Dynamic data样本"""
    print("="*70)
    print("1. 加载Android Daily Use数据集")
    print("="*70)
    
    dynamic_dir = DATA_ROOT / "Dynamic data"
    all_files = list(dynamic_dir.glob("*/*/*.csv"))
    
    print(f"  发现 {len(all_files)} 个数据文件")
    
    # 采样加载
    dfs = []
    rows_loaded = 0
    
    for f in all_files:
        if rows_loaded >= sample_size:
            break
        try:
            df = pd.read_csv(f, nrows=max(1000, sample_size // len(all_files)))
            dfs.append(df)
            rows_loaded += len(df)
        except Exception as e:
            continue
    
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"  加载 {len(df_all):,} 条记录")
    
    # 预处理
    # 将数值列转换
    numeric_cols = ['screen_status', 'bright_level', 'cpu_usage', 'gps_status', 
                    'battery_level', 'battery_power', 'battery_temperature',
                    'wifi_status', 'bluetooth']
    
    for col in numeric_cols:
        if col in df_all.columns:
            df_all[col] = pd.to_numeric(df_all[col], errors='coerce')
    
    # 过滤有效数据
    df_clean = df_all.dropna(subset=['screen_status', 'bright_level', 'cpu_usage'])
    print(f"  清洗后 {len(df_clean):,} 条有效记录")
    
    return df_clean


# ============================================================================
# 2. K-means场景聚类
# ============================================================================

def cluster_usage_scenarios(df: pd.DataFrame, n_clusters: int = 5) -> Tuple[pd.DataFrame, Dict]:
    """使用K-means对使用场景进行聚类"""
    print("\n" + "="*70)
    print("2. K-means场景聚类分析")
    print("="*70)
    
    # 数据清洗：限制合理范围
    df = df.copy()
    df['bright_level'] = df['bright_level'].clip(0, 100)
    df['cpu_usage'] = df['cpu_usage'].clip(0, 100)
    df['screen_status'] = df['screen_status'].clip(0, 1)
    
    # 选择聚类特征（只用最核心的3个）
    features = ['screen_status', 'bright_level', 'cpu_usage']
    
    # 准备数据
    X = df[features].copy()
    
    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-means聚类
    print(f"\n  聚类特征: {features}")
    print(f"  聚类数量: {n_clusters}")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    df['cluster'] = labels
    
    # 统计每个簇的特征
    print("\n  聚类中心 (原始尺度):")
    print("-"*70)
    
    cluster_stats = {}
    
    for i in range(n_clusters):
        cluster_data = df[df['cluster'] == i]
        stats = {
            'count': len(cluster_data),
            'percentage': len(cluster_data) / len(df) * 100,
            'screen_status': cluster_data['screen_status'].mean(),
            'bright_level': cluster_data['bright_level'].mean(),
            'cpu_usage': cluster_data['cpu_usage'].mean(),
        }
        
        if 'battery_power' in df.columns:
            power_data = cluster_data['battery_power'].dropna()
            stats['power_mw'] = abs(power_data.mean()) * 1000 if len(power_data) > 0 else 0
        
        cluster_stats[i] = stats
    
    # 按综合使用强度排序（屏幕*亮度 + CPU）
    def usage_score(stats):
        return stats['screen_status'] * stats['bright_level'] + stats['cpu_usage']
    
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: usage_score(x[1]))
    
    # 根据特征组合智能命名场景
    def assign_scenario_name(stats):
        screen_on = stats['screen_status'] > 0.5
        brightness = stats['bright_level']
        cpu = stats['cpu_usage']
        
        if not screen_on and cpu < 50:
            return 'Idle'
        elif screen_on and brightness < 30 and cpu < 50:
            return 'Light'
        elif cpu > 80:
            if screen_on:
                return 'Extreme'
            else:
                return 'Heavy'  # 后台高负载
        elif screen_on and brightness > 60:
            return 'Video'  # 高亮度观看
        elif screen_on and cpu >= 50:
            return 'Moderate'
        else:
            return 'Light'
    
    print(f"{'簇ID':<6} {'场景名称':<12} {'占比':<8} {'屏幕状态':<10} {'亮度':<8} {'CPU使用率':<10}")
    print("-"*70)
    
    scenario_mapping = {}
    for cluster_id, stats in cluster_stats.items():
        name = assign_scenario_name(stats)
        scenario_mapping[cluster_id] = name
        
        screen_str = "ON" if stats['screen_status'] > 0.5 else "OFF"
        print(f"{cluster_id:<6} {name:<12} {stats['percentage']:.1f}%    {screen_str:<10} "
              f"{stats['bright_level']:.0f}%     {stats['cpu_usage']:.0f}%")
    
    return df, cluster_stats, scenario_mapping


def generate_scenario_table(cluster_stats: Dict, scenario_mapping: Dict) -> pd.DataFrame:
    """生成场景定义表（LaTeX格式）"""
    print("\n" + "="*70)
    print("3. 生成数据驱动的场景定义表")
    print("="*70)
    
    # 按CPU使用率排序
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['cpu_usage'])
    
    rows = []
    scenario_names_cn = {
        'Idle': '待机',
        'Light': '轻度',
        'Moderate': '中度', 
        'Heavy': '后台高负载',
        'Extreme': '极限使用',
        'Video': '视频观看'
    }
    
    for cluster_id, stats in sorted_clusters:
        name_en = scenario_mapping[cluster_id]
        name_cn = scenario_names_cn.get(name_en, name_en)
        
        row = {
            '场景': f"{name_en}（{name_cn}）",
            '样本占比': f"{stats['percentage']:.1f}%",
            '屏幕状态': 'ON' if stats['screen_status'] > 0.5 else 'OFF',
            '亮度(%)': f"{stats['bright_level']:.0f}",
            'CPU使用率(%)': f"{stats['cpu_usage']:.0f}",
        }
        
        if 'gps_status' in stats:
            row['GPS'] = 'ON' if stats['gps_status'] > 1.5 else 'OFF'
        
        rows.append(row)
    
    df_table = pd.DataFrame(rows)
    
    print("\n  LaTeX表格内容:")
    print("-"*70)
    print(df_table.to_string(index=False))
    
    # 保存CSV
    csv_path = OUTPUT_DIR / "scenario_clusters.csv"
    df_table.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n  已保存: {csv_path}")
    
    return df_table


# ============================================================================
# 3. TTE计算与验证
# ============================================================================

def extract_discharge_cycles(df: pd.DataFrame) -> List[Dict]:
    """从时序数据中提取完整的放电周期"""
    print("\n" + "="*70)
    print("4. 提取放电周期计算实测TTE")
    print("="*70)
    
    discharge_cycles = []
    
    # 按设备和日期分组
    if 'device_id' in df.columns and 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        for device_id in df['device_id'].unique():
            device_data = df[df['device_id'] == device_id].copy()
            device_data = device_data.sort_values('timestamp')
            
            # 识别放电段（电池电量持续下降）
            battery = device_data['battery_level'].values
            charging = device_data['battery_charging_status'].values if 'battery_charging_status' in device_data.columns else np.zeros(len(battery))
            
            # 找到非充电段
            in_discharge = False
            start_idx = 0
            start_level = 0
            
            for i in range(1, len(battery)):
                # 开始放电
                if not in_discharge and charging[i] != 2:  # 非充电状态
                    if battery[i] < battery[i-1]:  # 电量下降
                        in_discharge = True
                        start_idx = i-1
                        start_level = battery[i-1]
                
                # 结束放电（开始充电或电量回升）
                elif in_discharge:
                    if charging[i] == 2 or battery[i] > battery[i-1] + 2:  # 充电或电量回升
                        end_idx = i
                        end_level = battery[i-1]
                        
                        # 计算放电量和时间
                        soc_drop = start_level - end_level
                        if soc_drop >= 10:  # 至少放电10%
                            time_diff = (device_data.iloc[end_idx]['timestamp'] - 
                                        device_data.iloc[start_idx]['timestamp']).total_seconds()
                            
                            if time_diff > 0:
                                # 估算TTE（从当前电量到0）
                                discharge_rate = soc_drop / (time_diff / 3600)  # %/hour
                                estimated_tte = end_level / discharge_rate if discharge_rate > 0 else float('inf')
                                
                                # 计算这段时间的平均使用状态
                                segment = device_data.iloc[start_idx:end_idx]
                                
                                cycle = {
                                    'device_id': device_id,
                                    'start_soc': start_level,
                                    'end_soc': end_level,
                                    'soc_drop': soc_drop,
                                    'duration_hours': time_diff / 3600,
                                    'discharge_rate': discharge_rate,
                                    'estimated_tte_hours': estimated_tte,
                                    'avg_cpu': segment['cpu_usage'].mean() if 'cpu_usage' in segment.columns else 0,
                                    'avg_brightness': segment['bright_level'].mean() if 'bright_level' in segment.columns else 0,
                                    'screen_on_ratio': segment['screen_status'].mean() if 'screen_status' in segment.columns else 0,
                                }
                                discharge_cycles.append(cycle)
                        
                        in_discharge = False
    
    print(f"  找到 {len(discharge_cycles)} 个有效放电周期")
    
    return discharge_cycles


def validate_tte_predictions(discharge_cycles: List[Dict], cluster_stats: Dict) -> pd.DataFrame:
    """用实测TTE验证模型预测"""
    print("\n" + "="*70)
    print("5. TTE预测验证")
    print("="*70)
    
    if not discharge_cycles:
        print("  警告: 没有足够的放电周期数据进行验证")
        return pd.DataFrame()
    
    df_cycles = pd.DataFrame(discharge_cycles)
    
    # 按使用强度分组
    df_cycles['usage_intensity'] = pd.cut(
        df_cycles['avg_cpu'], 
        bins=[0, 30, 50, 70, 100],
        labels=['Light', 'Moderate', 'Heavy', 'Extreme']
    )
    
    # 统计每组的实测TTE
    print("\n  实测TTE统计 (按使用强度分组):")
    print("-"*70)
    print(f"{'使用强度':<12} {'样本数':<8} {'平均TTE(h)':<12} {'标准差':<10} {'中位数(h)':<12}")
    print("-"*70)
    
    validation_results = []
    
    for intensity in ['Light', 'Moderate', 'Heavy', 'Extreme']:
        group = df_cycles[df_cycles['usage_intensity'] == intensity]
        if len(group) > 0:
            avg_tte = group['estimated_tte_hours'].mean()
            std_tte = group['estimated_tte_hours'].std()
            median_tte = group['estimated_tte_hours'].median()
            
            print(f"{intensity:<12} {len(group):<8} {avg_tte:<12.1f} {std_tte:<10.1f} {median_tte:<12.1f}")
            
            validation_results.append({
                'intensity': intensity,
                'count': len(group),
                'mean_tte': avg_tte,
                'std_tte': std_tte,
                'median_tte': median_tte
            })
    
    return pd.DataFrame(validation_results)


# ============================================================================
# 4. 可视化
# ============================================================================

def plot_cluster_analysis(df: pd.DataFrame, cluster_stats: Dict, scenario_mapping: Dict):
    """绘制聚类分析可视化"""
    print("\n" + "="*70)
    print("6. 生成可视化图表")
    print("="*70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. 聚类分布散点图 (CPU vs Brightness)
    ax1 = axes[0, 0]
    colors = plt.cm.Set2(np.linspace(0, 1, len(cluster_stats)))
    
    for cluster_id, stats in cluster_stats.items():
        cluster_data = df[df['cluster'] == cluster_id]
        name = scenario_mapping[cluster_id]
        ax1.scatter(cluster_data['cpu_usage'].values[:1000], 
                   cluster_data['bright_level'].values[:1000],
                   c=[colors[cluster_id]], label=name, alpha=0.3, s=10)
    
    ax1.set_xlabel('CPU Usage (%)', fontsize=11)
    ax1.set_ylabel('Brightness Level (%)', fontsize=11)
    ax1.set_title('场景聚类分布 (K-means)', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 场景占比饼图
    ax2 = axes[0, 1]
    sizes = [stats['percentage'] for _, stats in sorted(cluster_stats.items(), key=lambda x: x[1]['cpu_usage'])]
    labels = [scenario_mapping[cid] for cid, _ in sorted(cluster_stats.items(), key=lambda x: x[1]['cpu_usage'])]
    
    ax2.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax2.set_title('场景分布占比', fontsize=12, fontweight='bold')
    
    # 3. 各场景特征对比 (雷达图风格的柱状图)
    ax3 = axes[1, 0]
    features = ['CPU使用率', '屏幕亮度', '屏幕开启率']
    x = np.arange(len(features))
    width = 0.15
    
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['cpu_usage'])
    for i, (cluster_id, stats) in enumerate(sorted_clusters):
        name = scenario_mapping[cluster_id]
        values = [
            stats['cpu_usage'],
            stats['bright_level'],
            stats['screen_status'] * 100
        ]
        ax3.bar(x + i*width, values, width, label=name, color=colors[cluster_id])
    
    ax3.set_xlabel('特征', fontsize=11)
    ax3.set_ylabel('值 (%)', fontsize=11)
    ax3.set_title('各场景特征对比', fontsize=12, fontweight='bold')
    ax3.set_xticks(x + width * 2)
    ax3.set_xticklabels(features)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. CPU使用率分布直方图
    ax4 = axes[1, 1]
    for cluster_id, stats in sorted_clusters:
        cluster_data = df[df['cluster'] == cluster_id]
        name = scenario_mapping[cluster_id]
        ax4.hist(cluster_data['cpu_usage'].values, bins=50, alpha=0.5, 
                label=name, color=colors[cluster_id])
    
    ax4.set_xlabel('CPU Usage (%)', fontsize=11)
    ax4.set_ylabel('Frequency', fontsize=11)
    ax4.set_title('各场景CPU使用率分布', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'scenario_clustering_analysis.png', dpi=150)
    print(f"  已保存: scenario_clustering_analysis.png")
    
    plt.close()


def plot_tte_validation(validation_df: pd.DataFrame, discharge_cycles: List[Dict]):
    """绘制TTE验证图"""
    if validation_df.empty or not discharge_cycles:
        print("  跳过TTE验证图（数据不足）")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. 实测TTE分布
    ax1 = axes[0]
    df_cycles = pd.DataFrame(discharge_cycles)
    
    # 过滤异常值
    tte_valid = df_cycles['estimated_tte_hours']
    tte_valid = tte_valid[(tte_valid > 0) & (tte_valid < 50)]
    
    ax1.hist(tte_valid, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.axvline(tte_valid.median(), color='red', linestyle='--', linewidth=2, label=f'中位数: {tte_valid.median():.1f}h')
    ax1.set_xlabel('TTE (hours)', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('实测TTE分布 (Android Daily Use Dataset)', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. TTE vs CPU使用率
    ax2 = axes[1]
    df_plot = df_cycles[(df_cycles['estimated_tte_hours'] > 0) & (df_cycles['estimated_tte_hours'] < 50)]
    
    ax2.scatter(df_plot['avg_cpu'], df_plot['estimated_tte_hours'], alpha=0.5, s=30, c='steelblue')
    ax2.set_xlabel('Average CPU Usage (%)', fontsize=11)
    ax2.set_ylabel('Estimated TTE (hours)', fontsize=11)
    ax2.set_title('TTE vs CPU使用率 (实测数据)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 添加趋势线
    if len(df_plot) > 10:
        z = np.polyfit(df_plot['avg_cpu'], df_plot['estimated_tte_hours'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df_plot['avg_cpu'].min(), df_plot['avg_cpu'].max(), 100)
        ax2.plot(x_line, p(x_line), 'r--', linewidth=2, label='趋势线')
        ax2.legend()
    
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'tte_validation.png', dpi=150)
    print(f"  已保存: tte_validation.png")
    
    plt.close()


# ============================================================================
# 5. 生成LaTeX表格
# ============================================================================

def generate_latex_table(cluster_stats: Dict, scenario_mapping: Dict) -> str:
    """生成LaTeX格式的场景定义表"""
    print("\n" + "="*70)
    print("7. 生成LaTeX表格代码")
    print("="*70)
    
    # 按CPU使用率排序
    sorted_clusters = sorted(cluster_stats.items(), key=lambda x: x[1]['cpu_usage'])
    
    latex = r"""
\begin{table}[H]
\centering
\caption{使用场景参数配置（基于Android Daily Use数据集K-means聚类）}
\label{tab:q2_scenarios}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{场景} & \textbf{样本占比} & \textbf{屏幕} & \textbf{亮度}(\%) & \textbf{CPU}(\%) & \textbf{聚类方法} \\
\midrule
"""
    
    scenario_names_cn = {
        'Idle': '待机',
        'Light': '轻度',
        'Moderate': '中度', 
        'Heavy': '重度',
        'Extreme': '极限'
    }
    
    for cluster_id, stats in sorted_clusters:
        name_en = scenario_mapping[cluster_id]
        name_cn = scenario_names_cn.get(name_en, name_en)
        screen = 'ON' if stats['screen_status'] > 0.5 else 'OFF'
        
        latex += f"{name_en}（{name_cn}） & {stats['percentage']:.1f}\\% & {screen} & "
        latex += f"{stats['bright_level']:.0f} & {stats['cpu_usage']:.0f} & K-means \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    
    print(latex)
    
    # 保存到文件
    with open(OUTPUT_DIR / "scenario_table.tex", 'w', encoding='utf-8') as f:
        f.write(latex)
    print(f"\n  已保存: scenario_table.tex")
    
    return latex


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    print("\n" + "="*70)
    print("Q2 数据驱动场景定义与TTE验证")
    print("使用 Android Daily Use Dataset (DIB2024)")
    print("="*70)
    
    # 1. 加载数据
    df = load_dynamic_data(sample_size=200000)
    
    # 2. K-means场景聚类
    df, cluster_stats, scenario_mapping = cluster_usage_scenarios(df, n_clusters=5)
    
    # 3. 生成场景定义表
    scenario_table = generate_scenario_table(cluster_stats, scenario_mapping)
    
    # 4. 提取放电周期计算实测TTE
    discharge_cycles = extract_discharge_cycles(df)
    
    # 5. TTE验证
    validation_df = validate_tte_predictions(discharge_cycles, cluster_stats)
    
    # 6. 可视化
    plot_cluster_analysis(df, cluster_stats, scenario_mapping)
    plot_tte_validation(validation_df, discharge_cycles)
    
    # 7. 生成LaTeX表格
    latex_table = generate_latex_table(cluster_stats, scenario_mapping)
    
    print("\n" + "="*70)
    print("分析完成！输出文件:")
    print("="*70)
    print(f"  - {OUTPUT_DIR / 'scenario_clusters.csv'}")
    print(f"  - {OUTPUT_DIR / 'scenario_clustering_analysis.png'}")
    print(f"  - {OUTPUT_DIR / 'tte_validation.png'}")
    print(f"  - {OUTPUT_DIR / 'scenario_table.tex'}")
    
    return {
        'cluster_stats': cluster_stats,
        'scenario_mapping': scenario_mapping,
        'discharge_cycles': discharge_cycles,
        'validation_df': validation_df
    }


if __name__ == "__main__":
    results = main()
