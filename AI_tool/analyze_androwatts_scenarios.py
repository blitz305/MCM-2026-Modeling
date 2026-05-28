# -*- coding: utf-8 -*-
"""
从AndroWatts数据集统计各组件负载的分位数分布
用于数据驱动的场景定义
"""
import pandas as pd
import numpy as np

# 读取数据
df = pd.read_csv(r"E:\MCM\AndroWatts（Zenodo，CC BY 4.0）\material\res_test\aggregated.csv")

print(f"数据集样本数: {len(df)}")
print("="*60)

# 分析关键变量的分位数
variables = {
    'Brightness': 'Brightness',  # 屏幕亮度 (0-100)
    'CPU_LITTLE_FREQ_KHz': 'CPU_LITTLE_FREQ_KHz',  # CPU小核频率
    'CPU_MID_FREQ_KHz': 'CPU_MID_FREQ_KHz',  # CPU中核频率
    'CPU_BIG_FREQ_KHz': 'CPU_BIG_FREQ_KHz',  # CPU大核频率
    'GPU0_FREQ': 'GPU0_FREQ',  # GPU频率
    'TOTAL_DATA_WIFI_BYTES': 'TOTAL_DATA_WIFI_BYTES',  # WiFi数据量
}

# 功耗变量 (μW单位)
power_vars = {
    'Display': 'Display_ENERGY_UW',
    'CPU_BIG': 'CPU_BIG_ENERGY_UW', 
    'CPU_MID': 'CPU_MID_ENERGY_UW',
    'CPU_LITTLE': 'CPU_LITTLE_ENERGY_UW',
    'GPU': 'GPU_ENERGY_UW',
    'WiFi/BT': 'WLANBT_ENERGY_UW',
    'GPS': 'GPS_ENERGY_UW',
    'Cellular': 'CELLULAR_ENERGY_UW',
}

print("\n=== 使用状态分位数统计 ===")
print(f"{'变量':<25} {'P10':<12} {'P25':<12} {'P50':<12} {'P75':<12} {'P90':<12}")
print("-"*85)

for name, col in variables.items():
    if col in df.columns:
        data = pd.to_numeric(df[col], errors='coerce').dropna()
        p10 = data.quantile(0.10)
        p25 = data.quantile(0.25)
        p50 = data.quantile(0.50)
        p75 = data.quantile(0.75)
        p90 = data.quantile(0.90)
        print(f"{name:<25} {p10:<12.0f} {p25:<12.0f} {p50:<12.0f} {p75:<12.0f} {p90:<12.0f}")

print("\n=== 功耗分位数统计 (mW) ===")
print(f"{'组件':<15} {'P10':<10} {'P25':<10} {'P50':<10} {'P75':<10} {'P90':<10} {'Max':<10}")
print("-"*75)

for name, col in power_vars.items():
    if col in df.columns:
        data = pd.to_numeric(df[col], errors='coerce').dropna() / 1000  # μW -> mW
        p10 = data.quantile(0.10)
        p25 = data.quantile(0.25)
        p50 = data.quantile(0.50)
        p75 = data.quantile(0.75)
        p90 = data.quantile(0.90)
        pmax = data.max()
        print(f"{name:<15} {p10:<10.1f} {p25:<10.1f} {p50:<10.1f} {p75:<10.1f} {p90:<10.1f} {pmax:<10.1f}")

# 计算总功耗并分层
print("\n=== 总功耗分层分析 ===")
total_power_cols = [col for col in power_vars.values() if col in df.columns]
df['Total_Power_mW'] = df[total_power_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1) / 1000

percentiles = [0, 10, 25, 50, 75, 90, 100]
print(f"{'分位点':<10} {'总功耗(mW)':<15}")
print("-"*30)
for p in percentiles:
    val = df['Total_Power_mW'].quantile(p/100)
    print(f"P{p:<8} {val:<15.0f}")

# 按分位数定义场景
print("\n" + "="*60)
print("=== 数据驱动的场景定义建议 ===")
print("="*60)

# 屏幕亮度
brightness = pd.to_numeric(df['Brightness'], errors='coerce').dropna()
print(f"\n屏幕亮度分布:")
print(f"  - Idle (P0): 屏幕关闭 (亮度=0)")
print(f"  - Light (P25): 亮度={brightness.quantile(0.25):.0f}%")
print(f"  - Moderate (P50): 亮度={brightness.quantile(0.50):.0f}%")
print(f"  - Heavy (P75): 亮度={brightness.quantile(0.75):.0f}%")
print(f"  - Gaming (P90): 亮度={brightness.quantile(0.90):.0f}%")

# CPU频率 -> 负载估算
cpu_big = pd.to_numeric(df['CPU_BIG_FREQ_KHz'], errors='coerce').dropna()
cpu_max = cpu_big.max()
print(f"\nCPU大核频率分布 (max={cpu_max/1e6:.2f} GHz):")
print(f"  - Idle: {cpu_big.quantile(0.10)/cpu_max*100:.0f}% 负载 (P10)")
print(f"  - Light: {cpu_big.quantile(0.25)/cpu_max*100:.0f}% 负载 (P25)")
print(f"  - Moderate: {cpu_big.quantile(0.50)/cpu_max*100:.0f}% 负载 (P50)")
print(f"  - Heavy: {cpu_big.quantile(0.75)/cpu_max*100:.0f}% 负载 (P75)")
print(f"  - Gaming: {cpu_big.quantile(0.90)/cpu_max*100:.0f}% 负载 (P90)")

# GPU
gpu = pd.to_numeric(df['GPU0_FREQ'], errors='coerce').dropna()
gpu_max = gpu.max()
print(f"\nGPU频率分布 (max={gpu_max/1e6:.2f} MHz):")
print(f"  - Idle: {gpu.quantile(0.10)/gpu_max*100:.0f}% 负载")
print(f"  - Light: {gpu.quantile(0.25)/gpu_max*100:.0f}% 负载")
print(f"  - Moderate: {gpu.quantile(0.50)/gpu_max*100:.0f}% 负载")
print(f"  - Heavy: {gpu.quantile(0.75)/gpu_max*100:.0f}% 负载")
print(f"  - Gaming: {gpu.quantile(0.90)/gpu_max*100:.0f}% 负载")

# 输出LaTeX格式的表格
print("\n" + "="*60)
print("=== LaTeX表格格式（可直接复制）===")
print("="*60)

# 构建场景参数表
print("""
场景参数均基于AndroWatts数据集1000次测量的分位数统计：
- Idle: P10分位数（低活动状态）
- Light: P25分位数
- Moderate: P50分位数（中位数）
- Heavy: P75分位数
- Gaming: P90分位数（高活动状态）
""")
