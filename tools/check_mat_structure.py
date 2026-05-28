"""检查Oxford EIS MAT文件结构"""
import scipy.io
import os
import numpy as np

# 正确的路径
base = "新数据/13牛津大学电池驾驶循环数据集/13牛津大学电池驾驶循环数据集/Dataset/Oxford Path dependence battery degradation dataset/EIS/EIS"
bol_path = os.path.join(base, "BoL")
files = os.listdir(bol_path)[:5]

for f in files:
    print(f"\n=== {f} ===")
    filepath = os.path.join(bol_path, f)
    try:
        data = scipy.io.loadmat(filepath)
        print(f"Keys: {list(data.keys())}")
        for key in data.keys():
            if not key.startswith('_'):
                val = data[key]
                print(f"  {key}: type={type(val).__name__}, shape={getattr(val, 'shape', 'N/A')}")
                if hasattr(val, 'dtype'):
                    print(f"    dtype: {val.dtype}")
                    if val.dtype.names:
                        print(f"    struct fields: {val.dtype.names}")
                    if val.size < 20:
                        print(f"    value: {val}")
    except Exception as e:
        print(f"Error: {e}")

# 也检查MoL
print("\n" + "="*60)
print("检查MoL文件")
mol_path = os.path.join(base, "MoL")
if os.path.exists(mol_path):
    files = os.listdir(mol_path)[:3]
    for f in files:
        print(f"\n=== {f} ===")
        filepath = os.path.join(mol_path, f)
        try:
            data = scipy.io.loadmat(filepath)
            print(f"Keys: {list(data.keys())}")
            for key in data.keys():
                if not key.startswith('_'):
                    val = data[key]
                    print(f"  {key}: type={type(val).__name__}, shape={getattr(val, 'shape', 'N/A')}")
        except Exception as e:
            print(f"Error: {e}")
