"""
探索NASA随机电池使用数据集
"""
import scipy.io as sio
import numpy as np
import os

# 数据路径
base_path = r"E:\MCM\NASA随机电池使用数据集\dataset\dataset"

# 加载示例数据 - 均匀分布放电室温
data_path = os.path.join(base_path, 
    "Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post",
    "Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post",
    "data", "Matlab", "RW3.mat")

print("=" * 70)
print("NASA Randomized Battery Usage Dataset Explorer")
print("=" * 70)
print()

data = sio.loadmat(data_path)

print("1. Top-level keys:")
for key in data.keys():
    if not key.startswith('__'):
        val = data[key]
        if hasattr(val, 'shape'):
            print(f"   {key}: shape={val.shape}, dtype={val.dtype}")
        else:
            print(f"   {key}: {type(val)}")

print()

# 查看数据结构
rw_data = data['data']
print(f"2. Data structure:")
print(f"   Shape: {rw_data.shape}")
print(f"   dtype: {rw_data.dtype}")

# 探索嵌套结构
print()
print("3. Exploring nested structure:")

# .mat文件中的struct数组需要特殊处理
if rw_data.shape == (1, 1):
    inner = rw_data[0, 0]
    print(f"   Inner type: {type(inner)}")
    if hasattr(inner, 'dtype') and inner.dtype.names:
        print(f"   Field names: {inner.dtype.names}")
        for name in inner.dtype.names:
            field = inner[name]
            if hasattr(field, 'shape'):
                print(f"      {name}: shape={field.shape}")

# 尝试另一种方式
print()
print("4. Trying to access cycle data:")

try:
    # 访问第一层
    d = data['data']
    if d.shape == (1, 1):
        d = d[0, 0]
    
    # 查看所有字段
    if hasattr(d, 'dtype') and d.dtype.names:
        for name in d.dtype.names[:5]:  # 只看前5个
            field_data = d[name]
            print(f"   {name}:")
            if hasattr(field_data, 'shape'):
                print(f"      shape: {field_data.shape}")
                if field_data.size > 0:
                    # 继续探索嵌套
                    if field_data.ndim == 2:
                        sample = field_data[0, 0]
                        if hasattr(sample, 'dtype') and sample.dtype.names:
                            print(f"      sub-fields: {sample.dtype.names}")
except Exception as e:
    print(f"   Error: {e}")

# 尝试直接加载step数据
print()
print("5. Looking for cycle/step data:")

def explore_struct(struct, prefix=""):
    """递归探索MATLAB struct"""
    if hasattr(struct, 'dtype') and struct.dtype.names:
        for name in struct.dtype.names:
            field = struct[name]
            if hasattr(field, 'shape'):
                if field.shape == (1, 1):
                    inner = field[0, 0]
                    if hasattr(inner, 'dtype') and inner.dtype.names:
                        print(f"{prefix}{name}: struct with fields {inner.dtype.names[:3]}...")
                        if len(prefix) < 6:  # 限制递归深度
                            explore_struct(inner, prefix + "  ")
                    elif isinstance(inner, np.ndarray):
                        print(f"{prefix}{name}: array shape={inner.shape}")
                    else:
                        print(f"{prefix}{name}: {type(inner)}")
                else:
                    print(f"{prefix}{name}: array shape={field.shape}")

d = data['data'][0, 0]
explore_struct(d, "   ")

# 查找具体的电压、电流数据
print()
print("6. Searching for voltage/current data:")

def find_data_arrays(struct, path=""):
    """查找数值数组"""
    results = []
    if hasattr(struct, 'dtype') and struct.dtype.names:
        for name in struct.dtype.names:
            field = struct[name]
            new_path = f"{path}.{name}" if path else name
            if hasattr(field, 'shape'):
                if field.shape == (1, 1):
                    inner = field[0, 0]
                    if isinstance(inner, np.ndarray) and inner.size > 10:
                        if inner.dtype in [np.float64, np.float32, np.int64, np.int32]:
                            results.append((new_path, inner.shape, inner.dtype))
                    elif hasattr(inner, 'dtype') and inner.dtype.names:
                        results.extend(find_data_arrays(inner, new_path))
                elif field.size > 10 and field.dtype in [np.float64, np.float32]:
                    results.append((new_path, field.shape, field.dtype))
    return results

arrays = find_data_arrays(d)
for path, shape, dtype in arrays[:10]:
    print(f"   {path}: shape={shape}, dtype={dtype}")

# 尝试提取放电循环数据
print()
print("7. Extracting discharge cycle data:")

try:
    # 常见的结构：data -> cycle -> step -> voltage/current/time
    cycles = d
    if 'cycle' in d.dtype.names:
        cycles = d['cycle'][0, 0]
    
    # 查看有多少个循环
    if hasattr(cycles, 'shape') and len(cycles.shape) >= 2:
        n_cycles = cycles.shape[1] if cycles.shape[0] == 1 else cycles.shape[0]
        print(f"   Number of cycles: {n_cycles}")
        
        # 查看第一个循环
        if n_cycles > 0:
            first_cycle = cycles[0, 0] if cycles.shape[0] == 1 else cycles[0]
            if hasattr(first_cycle, 'dtype') and first_cycle.dtype.names:
                print(f"   First cycle fields: {first_cycle.dtype.names}")
except Exception as e:
    print(f"   Error: {e}")

# 比较不同数据集
print()
print("=" * 70)
print("8. Comparing different datasets:")
print("=" * 70)

datasets = [
    ("Uniform Discharge (RT)", "Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/Battery_Uniform_Distribution_Discharge_Room_Temp_DataSet_2Post/data/Matlab/RW3.mat"),
    ("Skewed High (RT)", "RW_Skewed_High_Room_Temp_DataSet_2Post/RW_Skewed_High_Room_Temp_DataSet_2Post/data/Matlab/RW17.mat"),
    ("Skewed Low (RT)", "RW_Skewed_Low_Room_Temp_DataSet_2Post/RW_Skewed_Low_Room_Temp_DataSet_2Post/data/Matlab/RW13.mat"),
    ("Skewed High (40C)", "RW_Skewed_High_40C_DataSet_2Post/RW_Skewed_High_40C_DataSet_2Post/data/Matlab/RW25.mat"),
]

for name, path in datasets:
    try:
        full_path = os.path.join(base_path, path)
        d = sio.loadmat(full_path)['data'][0, 0]
        
        # 统计循环数
        if 'cycle' in d.dtype.names:
            cycles = d['cycle']
            n_cycles = cycles.shape[1] if cycles.shape[0] == 1 else cycles.shape[0]
            print(f"   {name}: {n_cycles} cycles")
        else:
            print(f"   {name}: loaded, structure differs")
    except Exception as e:
        print(f"   {name}: Error - {e}")

print()
print("Done!")
