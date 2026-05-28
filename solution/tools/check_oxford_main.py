"""检查Oxford Battery Degradation Dataset 1主数据文件"""
import scipy.io
import numpy as np

# 主数据文件
filepath = "新数据/13牛津大学电池驾驶循环数据集/13牛津大学电池驾驶循环数据集/Dataset/Oxford Battery Degradation Dataset 1/Oxford_Battery_Degradation_Dataset_1.mat"

print("加载Oxford Battery Degradation Dataset 1...")
data = scipy.io.loadmat(filepath)

print(f"\n顶层Keys: {[k for k in data.keys() if not k.startswith('_')]}")

for key in data.keys():
    if not key.startswith('_'):
        val = data[key]
        print(f"\n=== {key} ===")
        print(f"  Type: {type(val).__name__}, Shape: {getattr(val, 'shape', 'N/A')}")
        if hasattr(val, 'dtype'):
            print(f"  dtype: {val.dtype}")
            if val.dtype.names:
                print(f"  字段名: {val.dtype.names}")
                # 尝试深入探索
                if val.size > 0:
                    cell = val[0, 0]
                    print(f"  Cell[0,0] dtype.names: {cell.dtype.names if hasattr(cell.dtype, 'names') else 'N/A'}")
                    if hasattr(cell.dtype, 'names') and cell.dtype.names:
                        for field in cell.dtype.names[:10]:
                            try:
                                fval = cell[field]
                                print(f"    {field}: shape={getattr(fval, 'shape', 'N/A')}")
                            except:
                                print(f"    {field}: 无法访问")
