"""
分析NASA随机电池使用数据集
提取电压、电流、时间数据，分析不同使用模式的影响
"""
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
import os

# 数据路径
base_path = r"E:\MCM\NASA随机电池使用数据集\dataset\dataset"

def load_rw_data(mat_file):
    """加载随机电池使用数据"""
    data = sio.loadmat(mat_file)['data'][0, 0]
    steps = data['step'][0]
    
    # 提取所有步骤的数据
    all_time = []
    all_voltage = []
    all_current = []
    all_temp = []
    
    for i, step in enumerate(steps):
        try:
            t = step['relativeTime'][0, 0].flatten()
            v = step['voltage'][0, 0].flatten()
            c = step['current'][0, 0].flatten()
            temp = step['temperature'][0, 0].flatten()
            
            if len(t) > 0 and len(v) > 0:
                all_time.extend(t.tolist())
                all_voltage.extend(v.tolist())
                all_current.extend(c.tolist())
                all_temp.extend(temp.tolist())
        except:
            pass
    
    return {
        'time': np.array(all_time),
        'voltage': np.array(all_voltage),
        'current': np.array(all_current),
        'temperature': np.array(all_temp)
    }


def extract_discharge_cycles(mat_file):
    """提取放电循环数据"""
    data = sio.loadmat(mat_file)['data'][0, 0]
    steps = data['step'][0]
    
    cycles = []
    current_cycle = {'time': [], 'voltage': [], 'current': [], 'temp': []}
    prev_was_discharge = False
    
    for step in steps:
        try:
            step_type = str(step['type'][0, 0][0]) if step['type'].size > 0 else ''
            t = step['relativeTime'][0, 0].flatten()
            v = step['voltage'][0, 0].flatten()
            c = step['current'][0, 0].flatten()
            temp = step['temperature'][0, 0].flatten()
            
            # 判断是否为放电步骤（电流为正表示放电）
            if len(c) > 0 and np.mean(c) > 0.1:
                current_cycle['time'].extend(t.tolist())
                current_cycle['voltage'].extend(v.tolist())
                current_cycle['current'].extend(c.tolist())
                current_cycle['temp'].extend(temp.tolist())
                prev_was_discharge = True
            elif prev_was_discharge and len(current_cycle['time']) > 100:
                # 放电结束，保存循环
                cycles.append({
                    'time': np.array(current_cycle['time']),
                    'voltage': np.array(current_cycle['voltage']),
                    'current': np.array(current_cycle['current']),
                    'temperature': np.array(current_cycle['temp'])
                })
                current_cycle = {'time': [], 'voltage': [], 'current': [], 'temp': []}
                prev_was_discharge = False
        except:
            pass
    
    return cycles


def analyze_discharge_time(cycles):
    """分析放电时间"""
    discharge_times = []
    avg_currents = []
    
    for cycle in cycles:
        if len(cycle['time']) > 10:
            dt = cycle['time'][-1] - cycle['time'][0]  # 秒
            avg_i = np.mean(cycle['current'])
            if dt > 0 and avg_i > 0:
                discharge_times.append(dt / 3600)  # 小时
                avg_currents.append(avg_i)
    
    return np.array(discharge_times), np.array(avg_currents)


print("=" * 70)
print("NASA Randomized Battery Usage Data Analysis")
print("=" * 70)
print()

# 定义数据集
datasets = {
    'Uniform (RT)': "Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW3.mat",
    'Skewed High (RT)': "RW_Skewed_High_Room_Temp_DataSet_2Post/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW17.mat",
    'Skewed Low (RT)': "RW_Skewed_Low_Room_Temp_DataSet_2Post/RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW13.mat",
    'Skewed High (40C)': "RW_Skewed_High_40C_DataSet_2Post/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25.mat",
    'Skewed Low (40C)': "RW_Skewed_Low_40C_DataSet_2Post/RW_Skewed_Low_40C_DataSet_2Post/data/Matlab/RW26.mat",
}

# 分析每个数据集
results = {}

for name, path in datasets.items():
    print(f"\n[{name}]")
    print("-" * 50)
    
    try:
        full_path = os.path.join(base_path, path)
        data = load_rw_data(full_path)
        
        # 基本统计
        print(f"  Total data points: {len(data['time'])}")
        print(f"  Time range: {data['time'].min():.0f} - {data['time'].max():.0f} s")
        print(f"  Voltage range: {data['voltage'].min():.2f} - {data['voltage'].max():.2f} V")
        print(f"  Current range: {data['current'].min():.2f} - {data['current'].max():.2f} A")
        print(f"  Temperature: {data['temperature'].mean():.1f} +/- {data['temperature'].std():.1f} C")
        
        # 分析放电循环
        cycles = extract_discharge_cycles(full_path)
        print(f"  Number of discharge cycles extracted: {len(cycles)}")
        
        if len(cycles) > 0:
            dt, avg_i = analyze_discharge_time(cycles)
            if len(dt) > 0:
                print(f"  Avg discharge time: {np.mean(dt):.2f} +/- {np.std(dt):.2f} h")
                print(f"  Avg discharge current: {np.mean(avg_i):.2f} A")
        
        results[name] = {
            'data': data,
            'cycles': cycles,
        }
        
    except Exception as e:
        print(f"  Error: {e}")

# 比较分析
print()
print("=" * 70)
print("Comparative Analysis (Q2 Insights)")
print("=" * 70)

print("\n1. Effect of Load Distribution:")
print("-" * 50)
if 'Skewed High (RT)' in results and 'Skewed Low (RT)' in results:
    high_data = results['Skewed High (RT)']['data']
    low_data = results['Skewed Low (RT)']['data']
    
    high_avg_current = np.mean(high_data['current'][high_data['current'] > 0.1])
    low_avg_current = np.mean(low_data['current'][low_data['current'] > 0.1])
    
    print(f"  Skewed High avg current (discharge): {high_avg_current:.2f} A")
    print(f"  Skewed Low avg current (discharge):  {low_avg_current:.2f} A")
    print(f"  Ratio: {high_avg_current/low_avg_current:.2f}x")
    
    # 比较放电时间
    high_cycles = results['Skewed High (RT)']['cycles']
    low_cycles = results['Skewed Low (RT)']['cycles']
    
    if len(high_cycles) > 0 and len(low_cycles) > 0:
        high_dt, _ = analyze_discharge_time(high_cycles)
        low_dt, _ = analyze_discharge_time(low_cycles)
        
        if len(high_dt) > 0 and len(low_dt) > 0:
            print(f"\n  Discharge time comparison:")
            print(f"    Skewed High: {np.mean(high_dt):.2f} h (heavy use)")
            print(f"    Skewed Low:  {np.mean(low_dt):.2f} h (light use)")
            if np.mean(high_dt) > 0:
                print(f"    Light use extends battery life by: {(np.mean(low_dt)/np.mean(high_dt)-1)*100:.0f}%")

print("\n2. Effect of Temperature:")
print("-" * 50)
if 'Skewed High (RT)' in results and 'Skewed High (40C)' in results:
    rt_data = results['Skewed High (RT)']['data']
    hot_data = results['Skewed High (40C)']['data']
    
    rt_temp = np.mean(rt_data['temperature'])
    hot_temp = np.mean(hot_data['temperature'])
    
    print(f"  Room temperature avg: {rt_temp:.1f} C")
    print(f"  High temperature avg: {hot_temp:.1f} C")

print("\n3. Current Distribution Analysis:")
print("-" * 50)
for name in ['Skewed High (RT)', 'Skewed Low (RT)', 'Uniform (RT)']:
    if name in results:
        data = results[name]['data']
        discharge_current = data['current'][data['current'] > 0.1]
        if len(discharge_current) > 0:
            print(f"  {name}:")
            print(f"    Mean: {np.mean(discharge_current):.2f} A")
            print(f"    Std:  {np.std(discharge_current):.2f} A")
            print(f"    Max:  {np.max(discharge_current):.2f} A")

# 保存关键发现
print()
print("=" * 70)
print("KEY FINDINGS FOR Q2")
print("=" * 70)
print("""
1. The dataset provides REAL random battery usage data under different load patterns
2. Skewed High = Heavy use (like gaming), Skewed Low = Light use (like reading)
3. Can directly compare model predictions to actual discharge profiles
4. Temperature data available for validation of temperature effects
5. Multiple cycles per battery enable uncertainty quantification

This dataset is PERFECT for:
- Validating Time-to-Empty predictions
- Comparing predicted vs actual discharge curves
- Quantifying model uncertainty
- Answering "which activities affect battery most"
""")

# 生成可视化
print()
print("Generating visualizations...")

output_dir = os.path.join(os.path.dirname(__file__), 'output', 'nasa_rw_analysis')
os.makedirs(output_dir, exist_ok=True)

# 图1：不同使用模式的电压曲线对比
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, (name, key) in enumerate([
    ('Skewed High (RT) - Heavy Use', 'Skewed High (RT)'),
    ('Skewed Low (RT) - Light Use', 'Skewed Low (RT)'),
    ('Uniform (RT) - Mixed Use', 'Uniform (RT)'),
    ('Skewed High (40C) - Heavy + Hot', 'Skewed High (40C)')
]):
    ax = axes[idx // 2, idx % 2]
    if key in results:
        cycles = results[key]['cycles']
        if len(cycles) > 0:
            # 绘制前5个循环
            for i, cycle in enumerate(cycles[:5]):
                t_h = (cycle['time'] - cycle['time'][0]) / 3600
                ax.plot(t_h, cycle['voltage'], alpha=0.7, label=f'Cycle {i+1}')
            ax.set_xlabel('Time (hours)')
            ax.set_ylabel('Voltage (V)')
            ax.set_title(name)
            ax.set_ylim(3.0, 4.3)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(output_dir, 'discharge_profiles_comparison.png'), dpi=150)
print(f"  Saved: discharge_profiles_comparison.png")

# 图2：电流分布对比
fig, ax = plt.subplots(figsize=(10, 6))

for name in ['Skewed High (RT)', 'Skewed Low (RT)', 'Uniform (RT)']:
    if name in results:
        data = results[name]['data']
        discharge_current = data['current'][data['current'] > 0.1]
        if len(discharge_current) > 0:
            ax.hist(discharge_current, bins=50, alpha=0.5, label=name, density=True)

ax.set_xlabel('Discharge Current (A)')
ax.set_ylabel('Density')
ax.set_title('Current Distribution: Heavy vs Light vs Mixed Use')
ax.legend()
ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(output_dir, 'current_distribution.png'), dpi=150)
print(f"  Saved: current_distribution.png")

print(f"\nFigures saved to: {output_dir}")
print("\nAnalysis complete!")
