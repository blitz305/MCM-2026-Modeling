"""
生成模型外部验证R²条形图（只包含三个核心模型）
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 学术风格配置（统一使用matplotlib默认字体大小）
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'axes.linewidth': 1.2,
    'axes.unicode_minus': False,
})

# 创建输出目录
output_dir = Path("2026美赛论文/main/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# 三个核心模型的验证结果
models = ['OCV Curve', 'Aging Model', 'Resistance Model']
r2_scores = [0.998, 0.973, 0.965]

# 创建图形
fig, ax = plt.subplots(figsize=(8, 4))

# 条形图（加细灰边）
bars = ax.barh(models, r2_scores, color='#27ae60', alpha=0.85, height=0.5,
               edgecolor='#7F8C8D', linewidth=1.2)

# 添加数值标签
for bar, score in zip(bars, r2_scores):
    ax.text(score + 0.01, bar.get_y() + bar.get_height()/2, f'{score:.3f}', 
            va='center', ha='left', fontsize=10, fontweight='bold')

# 添加阈值线（橙色，统一配色）
ax.axvline(x=0.9, color='#E67E22', linestyle='--', linewidth=1.5, alpha=0.8, label='Excellent ($R^2 \\geq 0.9$)')

# 设置坐标轴
ax.set_xlim([0.9, 1.02])
ax.set_xlabel('$R^2$ Value')
ax.set_title('External Validation on Oxford Battery Dataset')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3, axis='x')

# 反转y轴使OCV在最上面
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(output_dir / 'validation_r2.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"图片已保存到: {output_dir / 'validation_r2.png'}")
