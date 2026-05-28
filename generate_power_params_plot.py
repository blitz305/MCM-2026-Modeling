"""
生成功耗模型参数估计图
展示模型中各参数的估计值和估计方法
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

# 创建图形 - 单图
fig, ax = plt.subplots(figsize=(8, 6))
ax.axis('off')

# 模型参数估计结果
table_data = [
    # 屏幕模型
    ['Display', r'$P_{\mathrm{screen,base}}$', '3459.5 mW', 'Linear Reg.'],
    ['Display', r'$k_{\mathrm{brightness}}$', '110.7 mW/%', 'Linear Reg.'],
    # CPU模型
    ['CPU', r'$k_{\mathrm{big}}$', '7083.6 mW/GHz^a', 'Power-law'],
    ['CPU', r'$k_{\mathrm{mid}}$', '3104.7 mW/GHz^a', 'Power-law'],
    ['CPU', r'$k_{\mathrm{little}}$', '7260.3 mW/GHz^a', 'Power-law'],
    ['CPU', r'$\alpha$ (freq. exp.)', '2.49', 'Power-law'],
    # 网络模型
    ['Network', r'$P_{\mathrm{WiFi}}$', '7539.1 mW', 'Mean'],
    ['Network', r'$P_{\mathrm{cellular}}$', '212.5 mW', 'Mean'],
    ['Network', r'$P_{\mathrm{BT}}$', '1321.8 mW', 'Mean'],
    # GPS模型
    ['GPS', r'$P_{\mathrm{GPS,active}}$', '17.2 mW', 'Mean'],
    # 后台模型
    ['Background', r'$P_{\mathrm{GPU}}$', '6009.4 mW', 'Mean'],
    ['Background', r'$P_{\mathrm{memory}}$', '646.4 mW', 'Mean'],
    ['Background', r'$P_{\mathrm{sensors}}$', '375.7 mW', 'Mean'],
]

columns = ['Component', 'Parameter', 'Estimated Value', 'Method']

table = ax.table(cellText=table_data, colLabels=columns,
                  loc='center', cellLoc='center',
                  colWidths=[0.20, 0.32, 0.28, 0.20])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.0, 1.6)

# 设置表头样式
for i in range(len(columns)):
    table[(0, i)].set_facecolor('#2c3e50')
    table[(0, i)].set_text_props(color='white', fontweight='bold')

# 按组件分组着色
component_colors = {
    'Display': '#e8f4fd',
    'CPU': '#fef3e2', 
    'Network': '#e8f8f5',
    'GPS': '#fdeef4',
    'Background': '#f4ecf7'
}
for i in range(1, len(table_data) + 1):
    component = table_data[i-1][0]
    color = component_colors.get(component, '#ffffff')
    for j in range(len(columns)):
        table[(i, j)].set_facecolor(color)

ax.set_title('Power Model Parameters Estimated from AndroWatts Dataset (n=1000)', fontsize=12, pad=20)

plt.tight_layout()
plt.savefig(output_dir / 'power_params_combined.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"图片已保存到: {output_dir / 'power_params_combined.png'}")
