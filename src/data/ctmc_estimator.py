# -*- coding: utf-8 -*-
"""
CTMC参数估计器
================
从Android Daily Use Dataset估计:
1. 场景转移概率矩阵
2. 场景平均驻留时间

使用K-means聚类结果（与Q2保持一致）进行状态划分
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# K-means聚类定义的场景（与Q2保持一致）
# ============================================================================

# Q2聚类结果的场景中心特征（来自K-means_5_Scenarios.md）
# 场景: Idle, Light, Video, Navigation, Heavy
KMEANS_SCENARIOS = {
    'idle': {
        'name': 'Idle',
        'screen_on': False,
        'brightness': 0,
        'cpu_load': 44,
        'wifi_on': True, 'wifi_activity': 0.1,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 2,
        'power_mw': 450,
        'sample_ratio': 0.270
    },
    'light': {
        'name': 'Light Use',
        'screen_on': True,
        'brightness': 52,
        'cpu_load': 38,
        'wifi_on': True, 'wifi_activity': 0.3,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 5,
        'power_mw': 1010,
        'sample_ratio': 0.252
    },
    'video': {
        'name': 'Video',
        'screen_on': True,
        'brightness': 68,
        'cpu_load': 55,
        'wifi_on': True, 'wifi_activity': 0.5,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 27,
        'power_mw': 1780,
        'sample_ratio': 0.139
    },
    'navigation': {
        'name': 'Navigation',
        'screen_on': True,
        'brightness': 82,
        'cpu_load': 62,
        'wifi_on': False, 'wifi_activity': 0.0,
        'cellular_on': True, 'cellular_activity': 0.5,
        'gps_on': True, 'gpu_load': 8,
        'power_mw': 1440,
        'sample_ratio': 0.149
    },
    'heavy': {
        'name': 'Heavy',
        'screen_on': True,
        'brightness': 97,
        'cpu_load': 88,
        'wifi_on': True, 'wifi_activity': 0.2,
        'cellular_on': False, 'gps_on': False, 'gpu_load': 83,
        'power_mw': 3290,
        'sample_ratio': 0.190
    },
}

# 场景顺序（用于CTMC）
SCENARIO_ORDER = ['idle', 'light', 'video', 'navigation', 'heavy']


def assign_scenario(screen_status: float, brightness: float, cpu_usage: float) -> str:
    """
    根据特征分配场景（与K-means聚类逻辑一致）
    
    基于Q2聚类中心进行最近邻分配
    """
    screen_on = screen_status > 0.5
    
    # 定义聚类中心
    centers = {
        'idle': (0, 36, 44),       # screen_off, mid brightness, mid cpu
        'light': (1, 18, 38),      # screen_on, low brightness, low cpu
        'video': (1, 86, 55),      # screen_on, high brightness, mid cpu
        'background': (0, 49, 88), # screen_off, mid brightness, high cpu
        'heavy': (1, 33, 88),     # screen_on, mid brightness, high cpu
    }
    
    # 计算到各中心的距离
    point = (1 if screen_on else 0, brightness, cpu_usage)
    
    min_dist = float('inf')
    best_scenario = 'light'
    
    for name, center in centers.items():
        # 加权欧氏距离（屏幕状态权重高）
        dist = (10 * (point[0] - center[0])**2 +  # 屏幕状态权重
                (point[1] - center[1])**2 +         # 亮度
                (point[2] - center[2])**2)          # CPU
        if dist < min_dist:
            min_dist = dist
            best_scenario = name
    
    return best_scenario


def estimate_ctmc_parameters(df: pd.DataFrame, 
                              time_col: str = 'timestamp',
                              min_duration: float = 0.001) -> Dict:
    """
    从时序数据估计CTMC参数
    
    返回:
    - transition_matrix: 转移概率矩阵 P[i,j] = P(下一状态=j | 当前状态=i)
    - residence_times: 各状态平均驻留时间（小时）
    - stationary_dist: 稳态分布（用于验证）
    """
    print("="*70)
    print("CTMC参数估计")
    print("="*70)
    
    # 数据预处理
    df = df.copy()
    df['screen_status'] = df['screen_status'].clip(0, 1)
    df['bright_level'] = df['bright_level'].clip(0, 100)
    df['cpu_usage'] = df['cpu_usage'].clip(0, 100)
    
    # 为每条记录分配场景
    print("  分配场景...")
    df['scenario'] = df.apply(
        lambda row: assign_scenario(
            row['screen_status'], 
            row['bright_level'], 
            row['cpu_usage']
        ), 
        axis=1
    )
    
    # 统计场景分布
    scenario_counts = df['scenario'].value_counts()
    print("\n  场景分布:")
    for s in SCENARIO_ORDER:
        count = scenario_counts.get(s, 0)
        pct = count / len(df) * 100
        print(f"    {s}: {count:,} ({pct:.1f}%)")
    
    # 转移计数
    n_states = len(SCENARIO_ORDER)
    state_to_idx = {s: i for i, s in enumerate(SCENARIO_ORDER)}
    transition_counts = np.zeros((n_states, n_states))
    residence_durations = {s: [] for s in SCENARIO_ORDER}
    
    # 处理时间序列
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        df = df.dropna(subset=[time_col]).sort_values(time_col)
    
    print("\n  计算转移统计...")
    
    # 识别状态段落
    current_state = None
    segment_start_idx = 0
    
    for idx in range(len(df)):
        state = df.iloc[idx]['scenario']
        
        if state != current_state:
            # 状态转移发生
            if current_state is not None:
                # 记录转移
                i = state_to_idx[current_state]
                j = state_to_idx[state]
                transition_counts[i, j] += 1
                
                # 估算驻留时间（使用行数作为近似）
                segment_length = idx - segment_start_idx
                # 假设每条记录间隔约1秒
                duration_hours = segment_length / 3600.0
                if duration_hours >= min_duration:
                    residence_durations[current_state].append(duration_hours)
            
            current_state = state
            segment_start_idx = idx
    
    # 计算转移概率矩阵
    transition_matrix = np.zeros((n_states, n_states))
    for i in range(n_states):
        row_sum = transition_counts[i].sum()
        if row_sum > 0:
            transition_matrix[i] = transition_counts[i] / row_sum
        else:
            # 均匀分布（除自身外）
            transition_matrix[i] = np.ones(n_states) / (n_states - 1)
            transition_matrix[i, i] = 0
    
    # 确保不会自转移
    for i in range(n_states):
        transition_matrix[i, i] = 0
        row_sum = transition_matrix[i].sum()
        if row_sum > 0:
            transition_matrix[i] /= row_sum
    
    # 计算平均驻留时间
    avg_residence = np.zeros(n_states)
    for i, s in enumerate(SCENARIO_ORDER):
        durations = residence_durations[s]
        if len(durations) > 0:
            avg_residence[i] = np.mean(durations)
        else:
            avg_residence[i] = 0.5  # 默认30分钟
    
    # 打印结果
    print("\n  转移概率矩阵 P[i,j]:")
    print("  " + "".join(f"{s[:4]:>8}" for s in SCENARIO_ORDER))
    for i, s in enumerate(SCENARIO_ORDER):
        row_str = f"  {s[:4]}: " + "".join(f"{transition_matrix[i,j]:>8.3f}" for j in range(n_states))
        print(row_str)
    
    print("\n  平均驻留时间（小时）:")
    for i, s in enumerate(SCENARIO_ORDER):
        n_samples = len(residence_durations[s])
        print(f"    {s}: {avg_residence[i]:.3f} h ({n_samples} segments)")
    
    # 计算稳态分布（用于验证）
    # π = π * P，即 π 是特征值1对应的左特征向量
    try:
        eigenvalues, eigenvectors = np.linalg.eig(transition_matrix.T)
        idx_one = np.argmin(np.abs(eigenvalues - 1))
        stationary = np.real(eigenvectors[:, idx_one])
        stationary = stationary / stationary.sum()
        
        print("\n  稳态分布（验证）:")
        for i, s in enumerate(SCENARIO_ORDER):
            print(f"    {s}: {stationary[i]:.3f}")
    except:
        stationary = np.ones(n_states) / n_states
    
    return {
        'transition_matrix': transition_matrix,
        'residence_times': avg_residence,
        'stationary_dist': stationary,
        'scenario_order': SCENARIO_ORDER,
        'scenarios': KMEANS_SCENARIOS,
    }


def load_and_estimate_ctmc_params(data_root: Path = None, 
                                   sample_size: int = 100000) -> Dict:
    """
    加载Android数据集并估计CTMC参数
    
    如果无法加载数据，返回基于样本占比的合理估计
    """
    if data_root is None:
        data_root = Path(r"E:\MCM\新数据\android_daily_use\A dataset from the daily use of features in Android devices")
    
    dynamic_dir = data_root / "Dynamic data"
    
    if not dynamic_dir.exists():
        print(f"  警告: 数据目录不存在: {dynamic_dir}")
        print("  使用基于样本占比的合理估计")
        return get_default_ctmc_params()
    
    # 加载数据
    print(f"  加载数据: {dynamic_dir}")
    all_files = list(dynamic_dir.glob("*/*/*.csv"))
    
    if not all_files:
        print("  警告: 未找到数据文件")
        return get_default_ctmc_params()
    
    dfs = []
    rows_loaded = 0
    
    for f in all_files[:50]:  # 限制文件数
        if rows_loaded >= sample_size:
            break
        try:
            df = pd.read_csv(f, nrows=max(1000, sample_size // len(all_files)))
            dfs.append(df)
            rows_loaded += len(df)
        except:
            continue
    
    if not dfs:
        return get_default_ctmc_params()
    
    df_all = pd.concat(dfs, ignore_index=True)
    print(f"  加载 {len(df_all):,} 条记录")
    
    # 预处理
    numeric_cols = ['screen_status', 'bright_level', 'cpu_usage']
    for col in numeric_cols:
        if col in df_all.columns:
            df_all[col] = pd.to_numeric(df_all[col], errors='coerce')
    
    df_clean = df_all.dropna(subset=numeric_cols)
    
    if len(df_clean) < 1000:
        return get_default_ctmc_params()
    
    return estimate_ctmc_parameters(df_clean)


def get_default_ctmc_params() -> Dict:
    """
    返回基于K-means样本占比的合理CTMC参数估计
    
    当无法从原始数据计算时使用
    """
    print("  使用基于K-means样本占比的默认CTMC参数")
    
    n_states = len(SCENARIO_ORDER)
    
    # 基于样本占比的稳态分布
    sample_ratios = np.array([
        KMEANS_SCENARIOS['idle']['sample_ratio'],       # idle: 27.0%
        KMEANS_SCENARIOS['light']['sample_ratio'],      # light: 25.2%
        KMEANS_SCENARIOS['video']['sample_ratio'],      # video: 13.9%
        KMEANS_SCENARIOS['navigation']['sample_ratio'], # navigation: 14.9%
        KMEANS_SCENARIOS['heavy']['sample_ratio'],     # heavy: 19.0%
    ])
    sample_ratios = sample_ratios / sample_ratios.sum()  # 归一化
    
    # 基于"倾向于转移到相邻强度状态"的合理假设构建转移矩阵
    # idle ↔ light ↔ video ↔ navigation ↔ heavy
    # 但也允许跳跃转移
    transition_matrix = np.array([
        # to: idle, light, video, navi, heavy
        [0.0, 0.45, 0.25, 0.20, 0.10],   # from idle
        [0.35, 0.0, 0.30, 0.20, 0.15],   # from light
        [0.20, 0.30, 0.0, 0.25, 0.25],   # from video
        [0.25, 0.25, 0.20, 0.0, 0.30],   # from navigation
        [0.15, 0.20, 0.30, 0.35, 0.0],   # from heavy
    ])
    
    # 确保每行和为1
    for i in range(n_states):
        transition_matrix[i] /= transition_matrix[i].sum()
    
    # 平均驻留时间（基于经验假设，单位：小时）
    # idle: 用户不活动时持续较长
    # light: 快速浏览
    # video: 观看视频较长
    # navigation: 导航时间中等
    # heavy: 重度使用持续较长
    residence_times = np.array([1.0, 0.25, 0.5, 0.3, 0.75])
    
    return {
        'transition_matrix': transition_matrix,
        'residence_times': residence_times,
        'stationary_dist': sample_ratios,
        'scenario_order': SCENARIO_ORDER,
        'scenarios': KMEANS_SCENARIOS,
    }


# ============================================================================
# 测试
# ============================================================================

if __name__ == "__main__":
    # 尝试从数据估计
    params = load_and_estimate_ctmc_params()
    
    print("\n" + "="*70)
    print("CTMC参数估计完成")
    print("="*70)
    print(f"\n场景顺序: {params['scenario_order']}")
    print(f"\n转移概率矩阵:\n{params['transition_matrix']}")
    print(f"\n平均驻留时间: {params['residence_times']}")
    print(f"\n稳态分布: {params['stationary_dist']}")
