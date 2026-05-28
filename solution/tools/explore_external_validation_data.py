#!/usr/bin/env python3
"""
外部验证数据探索脚本

数据集：
1. Oxford Battery Degradation Dataset 1 - 用于老化模型、OCV曲线验证
2. Tour de France - 用于功耗模型验证

验证计划：
| 模型组件 | 建模数据 | 外部验证数据 |
|----------|----------|--------------|
| 功耗模型 | AndroWatts | Tour de France |
| 老化模型 | NASA | Oxford |
| OCV曲线  | NASA | Oxford (pseudo-OCV) |
| 内阻模型 | NASA | Oxford (EIS) |
"""

import numpy as np
import pandas as pd
from scipy.io import loadmat
import os
from pathlib import Path

# 路径配置
BASE_PATH = Path("E:/MCM/新数据")
OXFORD_PATH = BASE_PATH / "13牛津大学电池驾驶循环数据集/13牛津大学电池驾驶循环数据集/Dataset"
TOUR_PATH = BASE_PATH / "Tour_de_France_Data/Mesures_data_paper1_01_Avril2020"


def explore_oxford_degradation():
    """探索Oxford Battery Degradation Dataset 1"""
    print("=" * 60)
    print("1. Oxford Battery Degradation Dataset 1")
    print("=" * 60)
    
    # 示例文件（首次充放电循环）
    example_path = OXFORD_PATH / "Oxford Battery Degradation Dataset 1/ExampleDC_C1.mat"
    
    if not example_path.exists():
        print(f"文件不存在: {example_path}")
        return
    
    data = loadmat(str(example_path))
    example = data['ExampleDC_C1'][0, 0]
    
    # 充电数据
    ch = example['ch'][0, 0]
    print("\n【充电数据 (ch)】")
    print(f"  字段: {ch.dtype.names}")
    for name in ch.dtype.names:
        arr = ch[name]
        print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")
    
    # 放电数据
    dc = example['dc'][0, 0]
    print("\n【放电数据 (dc)】")
    print(f"  字段: {dc.dtype.names}")
    for name in dc.dtype.names:
        arr = dc[name]
        print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")
        if arr.size > 0:
            print(f"       范围: [{arr.min():.4f}, {arr.max():.4f}]")
    
    # 提取放电数据
    t = dc['t'].flatten() / 1000  # ms -> s
    v = dc['v'].flatten()  # V
    q = dc['q'].flatten()  # mAh
    T = dc['T'].flatten()  # °C
    i = dc['i'].flatten()  # mA
    
    print("\n【放电数据统计】")
    print(f"  时间范围: {t.min():.1f}s - {t.max():.1f}s ({(t.max()-t.min())/60:.1f} min)")
    print(f"  电压范围: {v.min():.3f}V - {v.max():.3f}V")
    print(f"  容量范围: {q.min():.1f}mAh - {q.max():.1f}mAh")
    print(f"  温度范围: {T.min():.1f}°C - {T.max():.1f}°C")
    print(f"  电流范围: {i.min():.1f}mA - {i.max():.1f}mA")
    
    # 检查大文件
    main_path = OXFORD_PATH / "Oxford Battery Degradation Dataset 1/Oxford_Battery_Degradation_Dataset_1.mat"
    if main_path.exists():
        size_mb = os.path.getsize(main_path) / (1024 * 1024)
        print(f"\n【主数据文件】")
        print(f"  路径: {main_path.name}")
        print(f"  大小: {size_mb:.1f} MB")
        print("  注意: 包含8个电池的完整老化数据（每100循环测一次）")


def explore_tour_de_france():
    """探索Tour de France数据集"""
    print("\n" + "=" * 60)
    print("2. Tour de France Dataset")
    print("=" * 60)
    
    # 列出所有场景
    scenarios = ['LVFF', 'LVVF', 'NFF', 'NVF']
    scenario_desc = {
        'LVFF': 'Local Video, Fixed Frequency',
        'LVVF': 'Local Video, Variable Frequency', 
        'NFF': 'Navigation, Fixed Frequency',
        'NVF': 'Navigation, Variable Frequency'
    }
    
    print("\n【场景分类】")
    for s in scenarios:
        path = TOUR_PATH / s
        if path.exists():
            files = [f for f in os.listdir(path) if f.endswith('.csv') and '_info' not in f]
            print(f"  {s} ({scenario_desc[s]}): {len(files)} 个测试文件")
    
    # 读取一个示例文件
    sample_file = TOUR_PATH / "LVFF/LVFF_freq0.3GHz_Caen_Domfront.csv"
    
    if not sample_file.exists():
        print(f"文件不存在: {sample_file}")
        return
    
    print(f"\n【示例文件分析: {sample_file.name}】")
    
    # 读取前两行（元数据）
    with open(sample_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"  元数据: {lines[1].strip()}")
    
    # 读取数据（跳过前3行）
    # 数据格式特殊，每列有独立的时间戳
    header_line = lines[3].strip()
    headers = [h.strip().strip('"') for h in header_line.split(',')]
    
    print(f"  列数: {len(headers)}")
    print("\n  关键列:")
    key_cols = [
        ('CPU1 Frequency [kHz]', 'CPU频率'),
        ('CPU1 Load [%]', 'CPU负载'),
        ('Screen Brightness', '屏幕亮度'),
        ('GPU Frequency [KHz]', 'GPU频率'),
        ('GPU Load [%]', 'GPU负载'),
        ('Battery Power* [uW] (Raw)', '电池功率(原始)'),
        ('Battery Power* [uW] (Delta)', '电池功率(变化)'),
        ('Battery Remaining (%) [%]', '电池剩余'),
        ('Battery Temperature [1/10 C]', '电池温度'),
        ('Mobile Data State', '移动数据状态'),
    ]
    
    for col_name, desc in key_cols:
        for i, h in enumerate(headers):
            if col_name in h:
                print(f"    列{i}: {col_name} - {desc}")
                break
    
    # 尝试解析数据
    print("\n【数据解析】")
    try:
        # 读取数据行
        data_lines = lines[4:104]  # 前100行数据
        
        # 解析特定列（电池功率、CPU负载等）
        power_col = 25  # Battery Power* [uW] (Raw)
        cpu_load_col = 3  # CPU1 Load [%]
        brightness_col = 19  # Screen Brightness
        battery_pct_col = 28  # Battery Remaining
        
        powers = []
        cpu_loads = []
        brightnesses = []
        battery_pcts = []
        
        for line in data_lines:
            parts = line.strip().split(',')
            if len(parts) > max(power_col, cpu_load_col, brightness_col, battery_pct_col):
                try:
                    powers.append(float(parts[power_col]))
                    cpu_loads.append(float(parts[cpu_load_col]))
                    brightnesses.append(float(parts[brightness_col]))
                    battery_pcts.append(float(parts[battery_pct_col]))
                except:
                    pass
        
        if powers:
            print(f"  电池功率: {np.mean(powers)/1000:.1f} mW (平均), "
                  f"范围 [{np.min(powers)/1000:.1f}, {np.max(powers)/1000:.1f}] mW")
        if cpu_loads:
            print(f"  CPU负载: {np.mean(cpu_loads):.1f}% (平均), "
                  f"范围 [{np.min(cpu_loads):.0f}, {np.max(cpu_loads):.0f}]%")
        if brightnesses:
            print(f"  屏幕亮度: {np.mean(brightnesses):.0f} (平均)")
        if battery_pcts:
            print(f"  电池电量: {battery_pcts[0]:.0f}% -> {battery_pcts[-1]:.0f}%")
            
    except Exception as e:
        print(f"  解析错误: {e}")


def explore_oxford_path_dependent():
    """探索Oxford Path Dependent数据集（有EIS数据）"""
    print("\n" + "=" * 60)
    print("3. Oxford Path Dependent Dataset (有EIS数据)")
    print("=" * 60)
    
    path_dep_dir = OXFORD_PATH / "Oxford Path dependence battery degradation dataset"
    
    if not path_dep_dir.exists():
        print(f"目录不存在: {path_dep_dir}")
        return
    
    print(f"\n【目录结构】")
    for item in os.listdir(path_dep_dir):
        item_path = path_dep_dir / item
        if os.path.isdir(item_path):
            sub_items = os.listdir(item_path)[:5]
            print(f"  {item}/")
            for sub in sub_items:
                print(f"    {sub}")
            if len(os.listdir(item_path)) > 5:
                print(f"    ... (共{len(os.listdir(item_path))}个文件)")
        else:
            size = os.path.getsize(item_path) / (1024*1024)
            print(f"  {item} ({size:.1f} MB)")


def summarize_validation_plan():
    """汇总验证计划"""
    print("\n" + "=" * 60)
    print("外部验证计划汇总")
    print("=" * 60)
    
    print("""
┌──────────────┬─────────────────┬──────────────────────────────────┐
│ 模型组件     │ 建模数据        │ 外部验证数据                     │
├──────────────┼─────────────────┼──────────────────────────────────┤
│ 功耗模型     │ AndroWatts      │ Tour de France (真实移动场景)    │
│              │ (实验室测试)    │ - 有CPU频率、负载、亮度、功率    │
├──────────────┼─────────────────┼──────────────────────────────────┤
│ 老化模型     │ NASA            │ Oxford Degradation 1             │
│ SOH(n)       │ (4个电池)       │ - 8个电池，每100循环测一次       │
├──────────────┼─────────────────┼──────────────────────────────────┤
│ OCV曲线      │ NASA            │ Oxford (pseudo-OCV测试)          │
│              │                 │ - C/24低速率放电                 │
├──────────────┼─────────────────┼──────────────────────────────────┤
│ 内阻模型     │ NASA            │ Oxford Path Dependent (EIS)      │
│ R(T)         │                 │ - 80%, 50%, 20% SOC的阻抗谱      │
├──────────────┼─────────────────┼──────────────────────────────────┤
│ 温度因子     │ NASA            │ ❌ 待寻找多温度数据集            │
│ β_T          │ (4°C,24°C,43°C) │                                  │
└──────────────┴─────────────────┴──────────────────────────────────┘
    """)


if __name__ == "__main__":
    print("=" * 60)
    print("外部验证数据集探索")
    print("=" * 60)
    
    explore_oxford_degradation()
    explore_tour_de_france()
    explore_oxford_path_dependent()
    summarize_validation_plan()
