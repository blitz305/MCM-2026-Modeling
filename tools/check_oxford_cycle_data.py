"""深入检查Oxford Battery Degradation Dataset 1的循环数据结构"""
import scipy.io
import numpy as np

filepath = "新数据/13牛津大学电池驾驶循环数据集/13牛津大学电池驾驶循环数据集/Dataset/Oxford Battery Degradation Dataset 1/Oxford_Battery_Degradation_Dataset_1.mat"

print("加载数据...")
data = scipy.io.loadmat(filepath)

# 检查Cell1的第一个循环
cell1 = data['Cell1'][0, 0]
cyc = cell1['cyc0000'][0, 0]

print("\n=== Cell1/cyc0000 结构 ===")
print(f"dtype.names: {cyc.dtype.names}")

# 列出所有字段及其信息
for field in cyc.dtype.names:
    val = cyc[field]
    if hasattr(val, 'shape'):
        print(f"  {field}: shape={val.shape}, dtype={val.dtype}")
        if val.size < 10 and val.size > 0:
            try:
                print(f"    value: {val.flatten()[:5]}")
            except:
                pass
    else:
        print(f"  {field}: {type(val)}")

# 查看是否有内阻相关字段
print("\n\n查找可能的内阻/阻抗数据字段...")
resistance_keywords = ['R', 'r', 'imp', 'Imp', 'ohm', 'Ohm', 'z', 'Z', 'res', 'Res']
for field in cyc.dtype.names:
    for kw in resistance_keywords:
        if kw in field:
            val = cyc[field]
            print(f"  找到: {field}, shape={val.shape}")
            if val.size <= 20:
                print(f"    值: {val.flatten()}")
            break
