"""
可视化模块
===========
提供电池模型结果的可视化功能

包括:
- SOC时间曲线
- 功耗分解图
- 多场景对比
- 敏感性热力图
- 蒙特卡洛分布图
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib import font_manager
from typing import Dict, List, Optional, Tuple
import sys
import os

# 设置中文字体 - Windows系统
def setup_chinese_font():
    """设置中文字体"""
    # Windows中文字体列表
    chinese_fonts = [
        'Microsoft YaHei',
        'SimHei', 
        'SimSun',
        'KaiTi',
        'FangSong',
        'STSong',
        'STHeiti'
    ]
    
    # 查找可用的中文字体
    available_fonts = [f.name for f in font_manager.fontManager.ttflist]
    
    for font in chinese_fonts:
        if font in available_fonts:
            plt.rcParams['font.sans-serif'] = [font, 'DejaVu Sans']
            plt.rcParams['font.family'] = 'sans-serif'
            plt.rcParams['axes.unicode_minus'] = False
            return font
    
    # 如果没有找到，使用默认设置
    plt.rcParams['axes.unicode_minus'] = False
    return None

# 初始化字体
_font = setup_chinese_font()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.solver import SimulationResult


class BatteryVisualizer:
    """电池模型可视化器"""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8),
                 style: str = 'seaborn-v0_8-whitegrid',
                 dpi: int = 150):
        """初始化
        
        Args:
            figsize: 图形大小
            style: matplotlib样式
            dpi: 分辨率
        """
        self.figsize = figsize
        self.dpi = dpi
        try:
            plt.style.use(style)
        except:
            plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn' in plt.style.available else 'default')
        
        # 配色方案
        self.colors = {
            'primary': '#2E86AB',
            'secondary': '#A23B72',
            'accent': '#F18F01',
            'success': '#2ECC71',
            'warning': '#F39C12',
            'danger': '#E74C3C',
            'dark': '#2C3E50',
            'light': '#ECF0F1'
        }
        
        # 场景颜色映射
        self.scenario_colors = [
            '#2E86AB', '#A23B72', '#F18F01', '#2ECC71', 
            '#9B59B6', '#E74C3C', '#1ABC9C', '#34495E'
        ]
    
    def plot_soc_curve(
        self,
        result: SimulationResult,
        ax: Optional[plt.Axes] = None,
        show_annotations: bool = True,
        title: Optional[str] = None
    ) -> plt.Axes:
        """绘制SOC时间曲线
        
        Args:
            result: 仿真结果
            ax: matplotlib轴对象
            show_annotations: 是否显示标注
            title: 图标题
        
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制SOC曲线
        ax.plot(result.time_hours, result.soc_percent, 
                color=self.colors['primary'], linewidth=2.5, label='SOC')
        
        # 填充区域
        ax.fill_between(result.time_hours, 0, result.soc_percent, 
                       alpha=0.3, color=self.colors['primary'])
        
        # 标注关键点
        if show_annotations:
            # 起始点
            ax.annotate(f'初始: {result.soc_percent[0]:.0f}%',
                       xy=(result.time_hours[0], result.soc_percent[0]),
                       xytext=(10, -20), textcoords='offset points',
                       fontsize=10, color=self.colors['dark'],
                       arrowprops=dict(arrowstyle='->', color=self.colors['dark']))
            
            # 终点或耗尽点
            end_time = result.time_hours[-1]
            end_soc = result.soc_percent[-1]
            
            if result.fully_discharged:
                ax.axvline(x=end_time, color=self.colors['danger'], 
                          linestyle='--', linewidth=1.5, alpha=0.7)
                ax.annotate(f'耗尽: {end_time:.1f}h',
                           xy=(end_time, 10),
                           xytext=(-60, 30), textcoords='offset points',
                           fontsize=10, color=self.colors['danger'],
                           arrowprops=dict(arrowstyle='->', color=self.colors['danger']))
            else:
                ax.annotate(f'{end_time:.1f}h: {end_soc:.0f}%',
                           xy=(end_time, end_soc),
                           xytext=(-80, 20), textcoords='offset points',
                           fontsize=10, color=self.colors['dark'],
                           arrowprops=dict(arrowstyle='->', color=self.colors['dark']))
        
        # 添加电量区域标识
        ax.axhspan(0, 20, alpha=0.1, color=self.colors['danger'], label='低电量')
        ax.axhspan(20, 50, alpha=0.1, color=self.colors['warning'], label='中等电量')
        ax.axhspan(50, 100, alpha=0.1, color=self.colors['success'], label='充足电量')
        
        # 设置轴标签
        ax.set_xlabel('时间 (小时)', fontsize=12)
        ax.set_ylabel('电池电量 (%)', fontsize=12)
        ax.set_xlim(0, max(result.time_hours[-1], 1))
        ax.set_ylim(0, 105)
        
        # 标题
        if title:
            ax.set_title(title, fontsize=14, fontweight='bold')
        else:
            ax.set_title(f'电池放电曲线 - {result.scenario_name}', 
                        fontsize=14, fontweight='bold')
        
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def plot_voltage_current(
        self,
        result: SimulationResult,
        axes: Optional[Tuple[plt.Axes, plt.Axes]] = None
    ) -> Tuple[plt.Axes, plt.Axes]:
        """绘制电压和电流曲线
        
        Args:
            result: 仿真结果
            axes: 两个轴对象的元组
        
        Returns:
            两个轴对象
        """
        if axes is None:
            fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=self.dpi, 
                                     sharex=True)
        
        ax1, ax2 = axes
        
        # 电压曲线
        ax1.plot(result.time_hours, result.voltage, 
                color=self.colors['secondary'], linewidth=2)
        ax1.set_ylabel('端电压 (V)', fontsize=12)
        ax1.set_ylim(2.8, 4.4)
        ax1.axhline(y=3.0, color=self.colors['danger'], linestyle='--', 
                   linewidth=1, alpha=0.7, label='截止电压')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_title('电压-电流变化曲线', fontsize=14, fontweight='bold')
        
        # 电流曲线
        ax2.plot(result.time_hours, result.current, 
                color=self.colors['accent'], linewidth=2)
        ax2.set_xlabel('时间 (小时)', fontsize=12)
        ax2.set_ylabel('放电电流 (mA)', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return ax1, ax2
    
    def plot_power_breakdown(
        self,
        power_dict: Dict[str, float],
        ax: Optional[plt.Axes] = None,
        title: str = '功耗分解'
    ) -> plt.Axes:
        """绘制功耗分解饼图
        
        Args:
            power_dict: 功耗字典
            ax: matplotlib轴对象
            title: 图标题
        
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8), dpi=self.dpi)
        
        # 过滤掉总功耗和零值
        data = {k: v for k, v in power_dict.items() 
                if k != 'total' and v > 0}
        
        labels = list(data.keys())
        values = list(data.values())
        total = sum(values)
        
        # 中文标签映射
        label_map = {
            'base': '基础待机',
            'screen': '屏幕',
            'cpu': 'CPU',
            'network': '网络',
            'gps': 'GPS',
            'background': '后台应用',
            'bluetooth': '蓝牙',
            'sensors': '传感器'
        }
        
        labels_cn = [label_map.get(l, l) for l in labels]
        
        # 颜色
        colors = self.scenario_colors[:len(labels)]
        
        # 绘制饼图
        wedges, texts, autotexts = ax.pie(
            values, 
            labels=labels_cn,
            autopct=lambda pct: f'{pct:.1f}%\n({pct/100*total:.0f}mW)',
            colors=colors,
            explode=[0.02] * len(values),
            shadow=True,
            startangle=90
        )
        
        # 设置字体
        for text in texts:
            text.set_fontsize(11)
        for autotext in autotexts:
            autotext.set_fontsize(9)
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax.set_title(f'{title}\n总功耗: {total:.0f} mW', 
                    fontsize=14, fontweight='bold')
        
        return ax
    
    def plot_scenario_comparison(
        self,
        results: Dict[str, SimulationResult],
        ax: Optional[plt.Axes] = None,
        metric: str = 'time_to_empty'
    ) -> plt.Axes:
        """绘制场景对比图
        
        Args:
            results: 仿真结果字典
            ax: matplotlib轴对象
            metric: 比较指标 ('time_to_empty', 'final_soc')
        
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6), dpi=self.dpi)
        
        names = list(results.keys())
        
        if metric == 'time_to_empty':
            values = []
            for name, res in results.items():
                if res.time_to_empty_hours:
                    values.append(res.time_to_empty_hours)
                else:
                    values.append(24)  # 如果未耗尽，显示24小时
            
            ylabel = '续航时间 (小时)'
            title = '不同场景续航时间对比'
        else:
            values = [res.soc_percent[-1] for res in results.values()]
            ylabel = '剩余电量 (%)'
            title = '24小时后剩余电量对比'
        
        # 绘制条形图
        bars = ax.bar(names, values, color=self.scenario_colors[:len(names)],
                     edgecolor='white', linewidth=1.5)
        
        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 5), textcoords='offset points',
                       ha='center', va='bottom', fontsize=11,
                       fontweight='bold')
        
        ax.set_xlabel('使用场景', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        
        # 旋转x轴标签
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        return ax
    
    def plot_multi_soc_curves(
        self,
        results: Dict[str, SimulationResult],
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """绘制多条SOC曲线对比
        
        Args:
            results: 仿真结果字典
            ax: matplotlib轴对象
        
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        for i, (name, result) in enumerate(results.items()):
            color = self.scenario_colors[i % len(self.scenario_colors)]
            ax.plot(result.time_hours, result.soc_percent,
                   color=color, linewidth=2, label=result.scenario_name)
        
        ax.set_xlabel('时间 (小时)', fontsize=12)
        ax.set_ylabel('电池电量 (%)', fontsize=12)
        ax.set_title('不同场景电量变化对比', fontsize=14, fontweight='bold')
        ax.set_xlim(0, None)
        ax.set_ylim(0, 105)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def plot_monte_carlo_distribution(
        self,
        mc_result: Dict,
        ax: Optional[plt.Axes] = None,
        title: str = '续航时间不确定性分布'
    ) -> plt.Axes:
        """绘制蒙特卡洛分布图
        
        Args:
            mc_result: 蒙特卡洛结果
            ax: matplotlib轴对象
            title: 图标题
        
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)
        
        # 转换为小时
        samples = np.array(mc_result['samples']) / 3600
        mean_h = mc_result['mean'] / 3600
        std_h = mc_result['std'] / 3600
        p5_h = mc_result['p5'] / 3600
        p95_h = mc_result['p95'] / 3600
        
        # 绘制直方图
        n, bins, patches = ax.hist(samples, bins=30, density=True,
                                   color=self.colors['primary'], alpha=0.7,
                                   edgecolor='white', linewidth=1)
        
        # 绘制核密度估计
        from scipy import stats
        kde = stats.gaussian_kde(samples)
        x_range = np.linspace(min(samples), max(samples), 100)
        ax.plot(x_range, kde(x_range), color=self.colors['secondary'],
               linewidth=2.5, label='核密度估计')
        
        # 标注统计量
        ax.axvline(x=mean_h, color=self.colors['danger'], linestyle='--',
                  linewidth=2, label=f'均值: {mean_h:.2f}h')
        ax.axvline(x=p5_h, color=self.colors['warning'], linestyle=':',
                  linewidth=2, label=f'5%分位: {p5_h:.2f}h')
        ax.axvline(x=p95_h, color=self.colors['warning'], linestyle=':',
                  linewidth=2, label=f'95%分位: {p95_h:.2f}h')
        
        # 填充置信区间
        ax.axvspan(p5_h, p95_h, alpha=0.2, color=self.colors['warning'],
                  label='90%置信区间')
        
        ax.set_xlabel('续航时间 (小时)', fontsize=12)
        ax.set_ylabel('概率密度', fontsize=12)
        ax.set_title(f'{title}\n(n={mc_result["n_valid"]}, μ={mean_h:.2f}h, σ={std_h:.2f}h)',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        return ax
    
    def plot_dashboard(
        self,
        result: SimulationResult,
        power_breakdown: Dict[str, float],
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """绘制综合仪表盘
        
        Args:
            result: 仿真结果
            power_breakdown: 功耗分解
            save_path: 保存路径
        
        Returns:
            matplotlib图形对象
        """
        fig = plt.figure(figsize=(16, 10), dpi=self.dpi)
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # SOC曲线 (左上, 跨2列)
        ax1 = fig.add_subplot(gs[0, :2])
        self.plot_soc_curve(result, ax=ax1)
        
        # 功耗分解 (右上)
        ax2 = fig.add_subplot(gs[0, 2])
        self.plot_power_breakdown(power_breakdown, ax=ax2)
        
        # 电压曲线 (左下)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(result.time_hours, result.voltage, 
                color=self.colors['secondary'], linewidth=2)
        ax3.set_xlabel('时间 (小时)', fontsize=11)
        ax3.set_ylabel('端电压 (V)', fontsize=11)
        ax3.set_title('端电压变化', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 电流曲线 (中下)
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(result.time_hours, result.current,
                color=self.colors['accent'], linewidth=2)
        ax4.set_xlabel('时间 (小时)', fontsize=11)
        ax4.set_ylabel('放电电流 (mA)', fontsize=11)
        ax4.set_title('放电电流变化', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 统计信息 (右下)
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('off')
        
        # 创建统计信息文本
        stats_text = f"""
        ━━━ 仿真统计 ━━━
        
        场景: {result.scenario_name}
        初始电量: {result.initial_soc*100:.0f}%
        
        {'续航时间: ' + f'{result.time_to_empty_hours:.2f} 小时' if result.time_to_empty_hours else '24h后剩余: ' + f'{result.soc_percent[-1]:.1f}%'}
        
        平均功耗: {np.mean(result.power):.0f} mW
        平均电流: {np.mean(result.current):.0f} mA
        
        电压范围: {result.voltage.min():.2f} - {result.voltage.max():.2f} V
        """
        
        ax5.text(0.1, 0.9, stats_text, transform=ax5.transAxes,
                fontsize=12, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor=self.colors['light'],
                         edgecolor=self.colors['dark'], alpha=0.8))
        
        # 总标题
        fig.suptitle('智能手机电池仿真仪表盘', fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=self.dpi)
        
        return fig
    
    def plot_temperature_effect(
        self,
        temps: List[float],
        capacity_factors: List[float],
        ax: Optional[plt.Axes] = None
    ) -> plt.Axes:
        """绘制温度影响曲线
        
        Args:
            temps: 温度列表 (°C)
            capacity_factors: 容量修正因子列表
            ax: matplotlib轴对象
        
        Returns:
            matplotlib轴对象
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)
        
        ax.plot(temps, np.array(capacity_factors) * 100, 
               color=self.colors['primary'], linewidth=2.5, marker='o')
        
        # 填充区域
        ax.fill_between(temps, 0, np.array(capacity_factors) * 100,
                       alpha=0.3, color=self.colors['primary'])
        
        # 标注最佳温度范围
        ax.axvspan(20, 30, alpha=0.2, color=self.colors['success'],
                  label='最佳温度范围')
        
        ax.set_xlabel('温度 (°C)', fontsize=12)
        ax.set_ylabel('有效容量 (%)', fontsize=12)
        ax.set_title('温度对电池有效容量的影响', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 110)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        return ax
    
    @staticmethod
    def show():
        """显示所有图形"""
        plt.show()
    
    @staticmethod
    def savefig(fig: plt.Figure, path: str, **kwargs):
        """保存图形
        
        Args:
            fig: matplotlib图形对象
            path: 保存路径
            **kwargs: 传递给savefig的其他参数
        """
        fig.savefig(path, bbox_inches='tight', **kwargs)


def test_visualizer():
    """测试可视化模块"""
    from models.solver import BatterySolver
    from models.battery_model import BatteryModel
    from config.parameters import USAGE_SCENARIOS
    
    print("=" * 60)
    print("可视化模块测试")
    print("=" * 60)
    
    # 创建模型和求解器
    model = BatteryModel()
    solver = BatterySolver(model)
    vis = BatteryVisualizer()
    
    # 运行仿真
    result = solver.simulate(USAGE_SCENARIOS['moderate'])
    
    # 测试各种可视化
    print("\n生成可视化图表...")
    
    # 1. SOC曲线
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    vis.plot_soc_curve(result, ax=ax1)
    
    # 2. 功耗分解
    power_breakdown = model.power_model.power_breakdown(USAGE_SCENARIOS['moderate'])
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    vis.plot_power_breakdown(power_breakdown, ax=ax2)
    
    # 3. 多场景对比
    scenarios = {
        'light': USAGE_SCENARIOS['light'],
        'moderate': USAGE_SCENARIOS['moderate'],
        'heavy': USAGE_SCENARIOS['heavy']
    }
    results = solver.compare_scenarios(scenarios)
    
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    vis.plot_multi_soc_curves(results, ax=ax3)
    
    # 4. 仪表盘
    fig4 = vis.plot_dashboard(result, power_breakdown)
    
    print("可视化测试完成!")
    print("请关闭图形窗口继续...")
    
    plt.show()


if __name__ == "__main__":
    test_visualizer()
