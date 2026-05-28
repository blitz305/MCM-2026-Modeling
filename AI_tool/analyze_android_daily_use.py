# -*- coding: utf-8 -*-
"""
分析Android Daily Use数据集对MCM论文Q1-Q4的价值
"""
import pandas as pd
import numpy as np
import os
from pathlib import Path

# 数据集根目录
DATA_ROOT = Path(r"E:\MCM\新数据\android_daily_use\A dataset from the daily use of features in Android devices")

print("="*70)
print("Android Daily Use Dataset 分析报告")
print("="*70)

# 1. 读取一个Dynamic data样本
dynamic_sample = DATA_ROOT / "Dynamic data" / "20230101" / "672d87e6755537a0" / "672d87e6755537a0_20230101_dynamic_processed.csv"
df_dynamic = pd.read_csv(dynamic_sample, nrows=10000)

print("\n=== Dynamic Data 字段分析 ===")
print(f"样本行数: {len(df_dynamic)}")
print(f"采样频率: 每秒1条 (秒级时序数据)")
print("\n关键字段:")

# 分类显示字段
categories = {
    "电池相关": ["battery_level", "battery_health", "battery_charging_status", 
                 "battery_temperature", "battery_current", "battery_voltage", "battery_power"],
    "屏幕相关": ["screen_status", "bright_level", "bright_mode", "screen_on_time"],
    "网络相关": ["network_mode", "mobile_mode", "mobile_status", "mobile_rx", "mobile_tx",
                 "wifi_status", "wifi_intensity", "wifi_speed", "wifi_rx", "wifi_tx"],
    "CPU相关": ["cpu_usage", "cpu_temperature", "frequency_core0", "frequency_core1", 
                "frequency_core2", "frequency_core3", "frequency_core4", "frequency_core5",
                "frequency_core6", "frequency_core7"],
    "功能开关": ["bluetooth", "gps_status", "gps_activity", "nfc", "flashlight", "airplane_mode"],
    "内存相关": ["ram_usage", "ram_free", "rom_usage", "rom_free"],
}

for cat, fields in categories.items():
    available = [f for f in fields if f in df_dynamic.columns]
    print(f"\n{cat} ({len(available)}个字段):")
    for f in available[:5]:  # 只显示前5个
        if f in df_dynamic.columns:
            data = pd.to_numeric(df_dynamic[f], errors='coerce')
            print(f"  - {f}: min={data.min():.2f}, median={data.median():.2f}, max={data.max():.2f}")

# 2. 统计电池相关数据
print("\n" + "="*70)
print("=== 对MCM论文的价值分析 ===")
print("="*70)

print("""
┌─────────────────────────────────────────────────────────────────────┐
│ Q1: SOC衰减模型                                                      │
├─────────────────────────────────────────────────────────────────────┤
│ ✅ battery_level: 真实SOC时序数据，可验证SOC衰减曲线                  │
│ ✅ battery_current/voltage/power: 实测功耗数据，可替代AndroWatts      │
│ ✅ battery_temperature: 温度时序数据，可验证温度-容量关系              │
│ ✅ cpu_usage + frequency_core*: CPU负载与频率数据，可验证CPU功耗模型  │
│ ✅ bright_level: 屏幕亮度时序，可验证显示功耗模型                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ Q2: TTE预测与场景定义                                                │
├─────────────────────────────────────────────────────────────────────┤
│ ✅ 秒级时序数据可直接计算实测TTE（从100%→0%的真实放电时间）            │
│ ✅ 场景定义可从真实使用模式聚类得到（替代主观P10/P25/P50...设定）       │
│ ✅ screen_status + cpu_usage + gps_status: 可构建数据驱动的场景分类   │
│ ✅ 多设备×多天数据: 可统计场景分布的置信区间                           │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ Q3: 敏感性分析                                                       │
├─────────────────────────────────────────────────────────────────────┤
│ ✅ 真实使用模式波动: 可从时序数据计算参数变异系数                      │
│ ✅ 温度-电池关系: 可验证假设A4（温度容量因子）                         │
│ ✅ 多设备数据: 可分析设备间差异（设备效应）                            │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│ Q4: 用户界面设计                                                     │
├─────────────────────────────────────────────────────────────────────┤
│ ✅ foreground_app: 应用使用时序，可分析用户行为模式                    │
│ ✅ 真实续航数据: 可作为UI预测准确性的benchmark                         │
└─────────────────────────────────────────────────────────────────────┘
""")

# 3. 统计数据规模
print("\n=== 数据规模统计 ===")

# 统计设备数量
static_dirs = list((DATA_ROOT / "Static data").glob("*/*"))
devices = set()
for d in static_dirs:
    if d.is_dir():
        devices.add(d.name)
print(f"设备数量: {len(devices)} 个独立设备")

# 统计天数
dynamic_dates = list((DATA_ROOT / "Dynamic data").glob("20*"))
print(f"时间跨度: {len(dynamic_dates)} 天 ({dynamic_dates[0].name} ~ {dynamic_dates[-1].name})")

# 估算总数据量
total_rows = 0
sample_files = list((DATA_ROOT / "Dynamic data").glob("*/*/*.csv"))[:10]
for f in sample_files:
    try:
        df = pd.read_csv(f, usecols=[0])
        total_rows += len(df)
    except:
        pass
avg_rows = total_rows / len(sample_files) if sample_files else 0
estimated_total = avg_rows * len(list((DATA_ROOT / "Dynamic data").glob("*/*/*.csv")))
print(f"估算总记录数: {estimated_total/1e6:.1f} M 条（秒级数据）")

# 4. 与现有数据对比
print("\n=== 与现有数据集对比 ===")
print("""
┌────────────────────┬─────────────────────┬─────────────────────┬─────────────────────┐
│ 特性               │ NASA电池老化         │ AndroWatts          │ Android Daily Use   │
├────────────────────┼─────────────────────┼─────────────────────┼─────────────────────┤
│ 数据类型           │ 电池循环老化         │ 基准测试功耗         │ 真实日常使用        │
│ 采样频率           │ 分钟级               │ 秒级                │ 秒级                │
│ 样本数             │ 4块电池              │ 1000次测试          │ 9+设备×100+天       │
│ 真实用户行为       │ ❌                   │ ❌                  │ ✅                  │
│ SOC时序            │ ✅                   │ ❌                  │ ✅                  │
│ 组件功耗分解       │ ❌                   │ ✅                  │ 部分✅              │
│ 温度数据           │ ✅                   │ ❌                  │ ✅                  │
│ 使用场景标签       │ ❌                   │ ❌                  │ 可从数据推断        │
└────────────────────┴─────────────────────┴─────────────────────┴─────────────────────┘
""")

print("\n=== 建议用途 ===")
print("""
1. 【场景定义】用真实使用数据聚类定义场景（替代分位数主观划分）
2. 【TTE验证】从battery_level时序提取实测TTE，验证模型预测准确性
3. 【功耗模型】用battery_power与组件状态（CPU/屏幕/GPS）回归验证功耗公式
4. 【行为模式】分析foreground_app+screen_status构建用户行为马尔可夫链
5. 【温度效应】验证battery_temperature与SOC衰减速率的关系
""")

# 5. 具体数值统计
print("\n=== 关键变量统计（从样本推断）===")
for col in ["battery_level", "battery_power", "cpu_usage", "bright_level", "battery_temperature"]:
    if col in df_dynamic.columns:
        data = pd.to_numeric(df_dynamic[col], errors='coerce').dropna()
        print(f"{col}:")
        print(f"  范围: [{data.min():.1f}, {data.max():.1f}]")
        print(f"  中位数: {data.median():.1f}")
        print(f"  标准差: {data.std():.2f}")
