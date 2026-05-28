"""
电池老化参数估计器
==================
从容量衰减数据估计老化模型参数

模型形式:
    SOH(n) = SOH_0 - gamma_sei * sqrt(n) - gamma_cycle * n - gamma_cal * days
    
简化模型 (仅循环老化):
    C(n) = C_0 * (1 - gamma * n^alpha)
    
其中:
    n: 等效循环次数
    gamma_sei: SEI膜生长系数
    gamma_cycle: 循环老化系数
    gamma_cal: 日历老化系数
    alpha: 老化指数 (通常0.5-1.0)
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Callable
from scipy.optimize import curve_fit, minimize, differential_evolution
import warnings


@dataclass
class AgingFitResult:
    """老化拟合结果"""
    model_type: str               # 模型类型
    
    # 模型参数
    C_0: float                    # 初始容量 (Ah)
    gamma_sei: float = 0.0        # SEI膜生长系数
    gamma_cycle: float = 0.0      # 循环老化系数
    gamma_cal: float = 0.0        # 日历老化系数
    alpha: float = 0.5            # 老化指数
    
    # 拟合质量
    rmse: float = 0.0             # 均方根误差 (Ah)
    r_squared: float = 0.0        # 决定系数
    mape: float = 0.0             # 平均绝对百分比误差 (%)
    n_points: int = 0             # 数据点数
    
    # 预测
    eol_cycles: Optional[int] = None  # 预测EOL循环数 (80% SOH)
    
    def predict_capacity(self, n: np.ndarray) -> np.ndarray:
        """预测给定循环数的容量"""
        n = np.atleast_1d(n)
        
        if self.model_type == 'power_law':
            # C(n) = C_0 * (1 - gamma_cycle * n^alpha)
            return self.C_0 * (1 - self.gamma_cycle * np.power(n, self.alpha))
        
        elif self.model_type == 'combined':
            # C(n) = C_0 * (1 - gamma_sei * sqrt(n) - gamma_cycle * n)
            return self.C_0 * (1 - self.gamma_sei * np.sqrt(n) - self.gamma_cycle * n)
        
        elif self.model_type == 'linear':
            # C(n) = C_0 - gamma_cycle * n
            return self.C_0 - self.gamma_cycle * n
        
        elif self.model_type == 'sqrt':
            # C(n) = C_0 - gamma_sei * sqrt(n)
            return self.C_0 - self.gamma_sei * np.sqrt(n)
        
        else:
            return self.C_0 * np.ones_like(n)
    
    def predict_soh(self, n: np.ndarray) -> np.ndarray:
        """预测给定循环数的SOH"""
        return self.predict_capacity(n) / self.C_0
    
    def predict_eol(self, soh_threshold: float = 0.8) -> int:
        """预测达到EOL的循环数"""
        # 二分搜索
        n_low, n_high = 0, 10000
        
        while n_high - n_low > 1:
            n_mid = (n_low + n_high) // 2
            soh = self.predict_soh(n_mid)
            
            if soh > soh_threshold:
                n_low = n_mid
            else:
                n_high = n_mid
        
        return n_high
    
    def __str__(self) -> str:
        lines = [
            "电池老化拟合结果",
            "=" * 50,
            f"模型类型: {self.model_type}",
            f"初始容量 C_0: {self.C_0:.4f} Ah",
            "",
            "老化参数:"
        ]
        
        if self.gamma_sei > 0:
            lines.append(f"  gamma_sei (SEI): {self.gamma_sei:.6f}")
        if self.gamma_cycle > 0:
            lines.append(f"  gamma_cycle: {self.gamma_cycle:.6f}")
        if self.gamma_cal > 0:
            lines.append(f"  gamma_cal: {self.gamma_cal:.6f}")
        if self.model_type == 'power_law':
            lines.append(f"  alpha (指数): {self.alpha:.3f}")
        
        lines.extend([
            "",
            "拟合质量:",
            f"  RMSE: {self.rmse*1000:.2f} mAh",
            f"  R²: {self.r_squared:.4f}",
            f"  MAPE: {self.mape:.2f}%",
            f"  数据点数: {self.n_points}",
            "",
            f"预测80% SOH循环数: {self.predict_eol(0.8)} 次",
            f"预测70% SOH循环数: {self.predict_eol(0.7)} 次"
        ])
        
        return "\n".join(lines)


class AgingEstimator:
    """电池老化参数估计器"""
    
    # 支持的模型类型
    MODELS = ['linear', 'sqrt', 'power_law', 'combined']
    
    def __init__(self, model_type: str = 'power_law'):
        """
        初始化估计器
        
        Args:
            model_type: 老化模型类型
                - 'linear': 线性衰减 C = C_0 - gamma * n
                - 'sqrt': 平方根衰减 C = C_0 - gamma * sqrt(n)
                - 'power_law': 幂律衰减 C = C_0 * (1 - gamma * n^alpha)
                - 'combined': 组合模型 C = C_0 * (1 - gamma_sei*sqrt(n) - gamma_cycle*n)
        """
        if model_type not in self.MODELS:
            raise ValueError(f"不支持的模型类型: {model_type}. 可选: {self.MODELS}")
        
        self.model_type = model_type
    
    def _linear_model(self, n: np.ndarray, C_0: float, gamma: float) -> np.ndarray:
        """线性老化模型"""
        return C_0 - gamma * n
    
    def _sqrt_model(self, n: np.ndarray, C_0: float, gamma: float) -> np.ndarray:
        """平方根老化模型"""
        return C_0 - gamma * np.sqrt(n)
    
    def _power_law_model(self, n: np.ndarray, C_0: float, gamma: float, alpha: float) -> np.ndarray:
        """幂律老化模型"""
        return C_0 * (1 - gamma * np.power(n + 1e-10, alpha))
    
    def _combined_model(self, n: np.ndarray, C_0: float, gamma_sei: float, gamma_cycle: float) -> np.ndarray:
        """组合老化模型"""
        return C_0 * (1 - gamma_sei * np.sqrt(n) - gamma_cycle * n)
    
    def fit(self,
            cycles: np.ndarray,
            capacities: np.ndarray,
            C_0: Optional[float] = None) -> AgingFitResult:
        """
        拟合老化模型
        
        Args:
            cycles: 循环次数数组
            capacities: 容量数组 (Ah)
            C_0: 初始容量 (如果已知)
            
        Returns:
            AgingFitResult对象
        """
        cycles = np.asarray(cycles).flatten()
        capacities = np.asarray(capacities).flatten()
        
        # 过滤有效数据
        valid = np.isfinite(cycles) & np.isfinite(capacities) & (capacities > 0)
        cycles = cycles[valid]
        capacities = capacities[valid]
        
        if len(cycles) < 3:
            raise ValueError("数据点数不足 (至少需要3个)")
        
        # 排序
        sort_idx = np.argsort(cycles)
        cycles = cycles[sort_idx]
        capacities = capacities[sort_idx]
        
        # 估计初始容量
        if C_0 is None:
            C_0 = capacities[0]
        
        # 根据模型类型进行拟合
        if self.model_type == 'linear':
            result = self._fit_linear(cycles, capacities, C_0)
        elif self.model_type == 'sqrt':
            result = self._fit_sqrt(cycles, capacities, C_0)
        elif self.model_type == 'power_law':
            result = self._fit_power_law(cycles, capacities, C_0)
        elif self.model_type == 'combined':
            result = self._fit_combined(cycles, capacities, C_0)
        else:
            raise ValueError(f"未知模型类型: {self.model_type}")
        
        # 计算拟合质量指标
        C_pred = result.predict_capacity(cycles)
        residuals = capacities - C_pred
        
        result.rmse = np.sqrt(np.mean(residuals**2))
        result.mape = np.mean(np.abs(residuals / capacities)) * 100
        
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((capacities - np.mean(capacities))**2)
        result.r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        result.n_points = len(cycles)
        result.eol_cycles = result.predict_eol(0.8)
        
        return result
    
    def _fit_linear(self, cycles: np.ndarray, capacities: np.ndarray, C_0: float) -> AgingFitResult:
        """拟合线性模型"""
        try:
            popt, _ = curve_fit(
                lambda n, gamma: self._linear_model(n, C_0, gamma),
                cycles, capacities,
                p0=[0.001],
                bounds=([0], [0.1])
            )
            gamma = popt[0]
        except:
            # 简单线性回归
            gamma = (C_0 - capacities[-1]) / cycles[-1] if cycles[-1] > 0 else 0.001
        
        return AgingFitResult(
            model_type='linear',
            C_0=C_0,
            gamma_cycle=gamma
        )
    
    def _fit_sqrt(self, cycles: np.ndarray, capacities: np.ndarray, C_0: float) -> AgingFitResult:
        """拟合平方根模型"""
        try:
            popt, _ = curve_fit(
                lambda n, gamma: self._sqrt_model(n, C_0, gamma),
                cycles, capacities,
                p0=[0.01],
                bounds=([0], [1.0])
            )
            gamma = popt[0]
        except:
            gamma = (C_0 - capacities[-1]) / np.sqrt(cycles[-1]) if cycles[-1] > 0 else 0.01
        
        return AgingFitResult(
            model_type='sqrt',
            C_0=C_0,
            gamma_sei=gamma
        )
    
    def _fit_power_law(self, cycles: np.ndarray, capacities: np.ndarray, C_0: float) -> AgingFitResult:
        """拟合幂律模型"""
        try:
            popt, _ = curve_fit(
                lambda n, gamma, alpha: self._power_law_model(n, C_0, gamma, alpha),
                cycles, capacities,
                p0=[0.001, 0.5],
                bounds=([0, 0.1], [0.1, 1.5]),
                maxfev=5000
            )
            gamma, alpha = popt
        except:
            # 降级为线性估计
            gamma = (1 - capacities[-1]/C_0) / cycles[-1] if cycles[-1] > 0 else 0.001
            alpha = 0.5
        
        return AgingFitResult(
            model_type='power_law',
            C_0=C_0,
            gamma_cycle=gamma,
            alpha=alpha
        )
    
    def _fit_combined(self, cycles: np.ndarray, capacities: np.ndarray, C_0: float) -> AgingFitResult:
        """拟合组合模型"""
        try:
            popt, _ = curve_fit(
                lambda n, g_sei, g_cycle: self._combined_model(n, C_0, g_sei, g_cycle),
                cycles, capacities,
                p0=[0.01, 0.0001],
                bounds=([0, 0], [0.5, 0.01]),
                maxfev=5000
            )
            gamma_sei, gamma_cycle = popt
        except:
            # 使用平方根模型的估计值
            gamma_sei = (C_0 - capacities[-1]) / (C_0 * np.sqrt(cycles[-1])) if cycles[-1] > 0 else 0.01
            gamma_cycle = 0.0
        
        return AgingFitResult(
            model_type='combined',
            C_0=C_0,
            gamma_sei=gamma_sei,
            gamma_cycle=gamma_cycle
        )
    
    def fit_best_model(self,
                       cycles: np.ndarray,
                       capacities: np.ndarray,
                       C_0: Optional[float] = None) -> Tuple[str, AgingFitResult]:
        """
        自动选择最佳模型
        
        Args:
            cycles: 循环次数数组
            capacities: 容量数组
            C_0: 初始容量
            
        Returns:
            (best_model_name, best_result)
        """
        best_r2 = -np.inf
        best_model = None
        best_result = None
        
        for model in self.MODELS:
            try:
                self.model_type = model
                result = self.fit(cycles, capacities, C_0)
                
                if result.r_squared > best_r2:
                    best_r2 = result.r_squared
                    best_model = model
                    best_result = result
            except Exception as e:
                continue
        
        if best_result is None:
            raise ValueError("所有模型拟合失败")
        
        self.model_type = best_model
        return best_model, best_result
    
    def fit_from_battery_data(self, battery_data) -> AgingFitResult:
        """
        从BatteryData对象拟合
        
        Args:
            battery_data: BatteryData对象 (来自nasa_aging_loader)
            
        Returns:
            AgingFitResult对象
        """
        cycles, capacities = battery_data.capacity_trajectory
        
        if len(cycles) < 3:
            raise ValueError(f"电池 {battery_data.battery_id} 放电循环数不足")
        
        return self.fit(cycles, capacities, C_0=capacities[0] if len(capacities) > 0 else None)
    
    def estimate_rul(self,
                     result: AgingFitResult,
                     current_cycle: int,
                     eol_threshold: float = 0.8) -> int:
        """
        估计剩余使用寿命 (RUL)
        
        Args:
            result: 拟合结果
            current_cycle: 当前循环数
            eol_threshold: EOL阈值 (SOH比例)
            
        Returns:
            剩余循环数
        """
        eol_cycle = result.predict_eol(eol_threshold)
        rul = max(0, eol_cycle - current_cycle)
        return rul


def demo_aging_estimation():
    """演示老化估计"""
    np.random.seed(42)
    
    # 模拟容量衰减数据 (幂律模型)
    # 真实参数: C_0 = 2.0 Ah, gamma = 0.001, alpha = 0.6
    cycles = np.arange(0, 500, 10)
    C_0_true = 2.0
    gamma_true = 0.001
    alpha_true = 0.6
    
    C_true = C_0_true * (1 - gamma_true * np.power(cycles + 1, alpha_true))
    C_noisy = C_true + 0.01 * np.random.randn(len(cycles))
    
    # 拟合
    estimator = AgingEstimator(model_type='power_law')
    result = estimator.fit(cycles, C_noisy, C_0=C_0_true)
    
    print(result)
    print(f"\n真实参数: C_0={C_0_true}, gamma={gamma_true}, alpha={alpha_true}")
    
    # 自动选择最佳模型
    print("\n自动选择最佳模型...")
    best_model, best_result = estimator.fit_best_model(cycles, C_noisy)
    print(f"最佳模型: {best_model}")
    print(f"R²: {best_result.r_squared:.4f}")


if __name__ == "__main__":
    demo_aging_estimation()
