"""检查NASA电池老化数据中的温度条件"""
import pandas as pd
import numpy as np

# 加载元数据
metadata = pd.read_csv("NASA电池老化/cleaned_dataset/metadata.csv")

print("NASA Battery Aging Dataset - 温度分析")
print("="*60)

# 检查温度列
print(f"\n环境温度分布:")
temp_counts = metadata['ambient_temperature'].value_counts().sort_index()
print(temp_counts)

print(f"\n各电池的测试温度:")
for battery in metadata['battery_id'].unique():
    temps = metadata[metadata['battery_id'] == battery]['ambient_temperature'].unique()
    print(f"  {battery}: {temps}")

# 检查是否有多温度测试
unique_temps = metadata['ambient_temperature'].unique()
print(f"\n唯一温度值: {unique_temps}")

# 解析: 4°C 是测试温度,24°C 是阻抗测试的环境温度
discharge_data = metadata[metadata['type'] == 'discharge']
print(f"\n放电测试的温度分布:")
print(discharge_data['ambient_temperature'].value_counts())
