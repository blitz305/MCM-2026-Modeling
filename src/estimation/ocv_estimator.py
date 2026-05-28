"""
OCV-SOC曲线参数估计器
=====================
从放电曲线拟合OCV-SOC多项式关系

模型形式:
    V_oc(SOC) = a_0 + a_1*SOC + a_2*SOC^2 + a_3*SOC^3 + ...
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from scipy.optimize import curve_fit, minimize
from scipy.interpolate import UnivariateSpline
import warnings


@dataclass
class OCVFitResult:
    """OCV拟合结果"""
    coefficients: np.ndarray      # 多项式系数 [a0, a1, a2, ...]
    poly_order: int               # 多项式阶数
    rmse: float                   # 均方根误差 (V)
    r_squared: float              # 决定系数 R²
    mae: float                    # 平均绝对误差 (V)
    max_error: float              # 最大误差 (V)
    
    # 拟合数据范围
    soc_min: float = 0.0
    soc_max: float = 1.0
    voltage_min: float = 3.0
    voltage_max: float = 4.2
    
    # 拟合使用的数据点数
    n_points: int = 0
    
    def predict(self, soc: np.ndarray) -> np.ndarray:
        """预测OCV"""
        soc = np.atleast_1d(soc)
        soc = np.clip(soc, 0, 1)
        return np.polyval(self.coefficients[::-1], soc)
    
    def __str__(self) -> str:
        lines = [
            "OCV-SOC拟合结果",
            "=" * 40,
            f"多项式阶数: {self.poly_order}",
            f"系数: {np.array2string(self.coefficients, precision=4)}",
            f"RMSE: {self.rmse*1000:.2f} mV",
            f"R²: {self.r_squared:.6f}",
            f"MAE: {self.mae*1000:.2f} mV",
            f"最大误差: {self.max_error*1000:.2f} mV",
            f"数据点数: {self.n_points}",
            f"SOC范围: [{self.soc_min:.2f}, {self.soc_max:.2f}]",
            f"电压范围: [{self.voltage_min:.2f}, {self.voltage_max:.2f}] V"
        ]
        return "\n".join(lines)


class OCVEstimator:
    """OCV-SOC曲线参数估计器"""
    
    # 常用锂电池OCV模型的初始猜测
    DEFAULT_INIT_GUESS = {
        3: [3.0, 1.5, -0.5, 0.2],       # 三阶多项式
        4: [3.0, 1.2, 0.0, -0.3, 0.3],  # 四阶多项式
        5: [3.0, 1.0, 0.5, -0.5, 0.2, 0.0]  # 五阶多项式
    }
    
    def __init__(self, poly_order: int = 3):
        """
        初始化估计器
        
        Args:
            poly_order: 多项式阶数 (默认3)
        """
        self.poly_order = poly_order
    
    def fit(self, 
            soc: np.ndarray,
            ocv: np.ndarray,
            weights: Optional[np.ndarray] = None) -> OCVFitResult:
        """
        拟合OCV-SOC曲线 (fit_polynomial的别名)
        
        Args:
            soc: SOC数据 [0,1]
            ocv: OCV数据 (V)
            weights: 拟合权重 (可选)
            
        Returns:
            OCVFitResult对象
        """
        return self.fit_polynomial(soc, ocv, weights)
    
    def fit_polynomial(self, 
                       soc: np.ndarray,
                       ocv: np.ndarray,
                       weights: Optional[np.ndarray] = None) -> OCVFitResult:
        """
        多项式拟合OCV-SOC曲线
        
        Args:
            soc: SOC数据 [0,1]
            ocv: OCV数据 (V)
            weights: 拟合权重 (可选)
            
        Returns:
            OCVFitResult对象
        """
        soc = np.asarray(soc).flatten()
        ocv = np.asarray(ocv).flatten()
        
        # 数据验证
        valid = np.isfinite(soc) & np.isfinite(ocv)
        soc = soc[valid]
        ocv = ocv[valid]
        
        if len(soc) < self.poly_order + 1:
            raise ValueError(f"数据点数({len(soc)})不足以拟合{self.poly_order}阶多项式")
        
        # 多项式拟合
        if weights is not None:
            weights = weights[valid]
            coeffs = np.polyfit(soc, ocv, self.poly_order, w=weights)
        else:
            coeffs = np.polyfit(soc, ocv, self.poly_order)
        
        # 转换为升序排列 [a0, a1, a2, ...]
        coefficients = coeffs[::-1]
        
        # 计算拟合质量指标
        ocv_pred = np.polyval(coeffs, soc)
        residuals = ocv - ocv_pred
        
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        max_error = np.max(np.abs(residuals))
        
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((ocv - np.mean(ocv))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        return OCVFitResult(
            coefficients=coefficients,
            poly_order=self.poly_order,
            rmse=rmse,
            r_squared=r_squared,
            mae=mae,
            max_error=max_error,
            soc_min=float(soc.min()),
            soc_max=float(soc.max()),
            voltage_min=float(ocv.min()),
            voltage_max=float(ocv.max()),
            n_points=len(soc)
        )
    
    def fit_with_constraints(self,
                             soc: np.ndarray,
                             ocv: np.ndarray,
                             v_min: float = 3.0,
                             v_max: float = 4.2) -> OCVFitResult:
        """
        带约束的OCV拟合
        确保OCV在[v_min, v_max]范围内单调递增
        
        Args:
            soc: SOC数据
            ocv: OCV数据
            v_min: 最小电压约束 (SOC=0时)
            v_max: 最大电压约束 (SOC=1时)
            
        Returns:
            OCVFitResult对象
        """
        soc = np.asarray(soc).flatten()
        ocv = np.asarray(ocv).flatten()
        
        # 定义目标函数
        def objective(coeffs):
            pred = np.polyval(coeffs[::-1], soc)
            return np.sum((ocv - pred)**2)
        
        # 定义约束
        def constraint_v_min(coeffs):
            # V(SOC=0) >= v_min
            return coeffs[0] - v_min
        
        def constraint_v_max(coeffs):
            # V(SOC=1) = sum(coeffs) <= v_max
            return v_max - np.sum(coeffs)
        
        def constraint_monotonic(coeffs):
            # 导数 >= 0 在[0,1]上
            # 简化检查: 在几个点检查导数
            test_soc = np.linspace(0, 1, 10)
            deriv_coeffs = np.polyder(coeffs[::-1])
            derivs = np.polyval(deriv_coeffs, test_soc)
            return derivs.min()
        
        # 初始猜测
        init_coeffs = self.DEFAULT_INIT_GUESS.get(
            self.poly_order, 
            [3.5] + [0.5/(self.poly_order)] * self.poly_order
        )
        
        # 优化
        constraints = [
            {'type': 'ineq', 'fun': constraint_v_min},
            {'type': 'ineq', 'fun': constraint_v_max},
            {'type': 'ineq', 'fun': constraint_monotonic}
        ]
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = minimize(objective, init_coeffs, method='SLSQP',
                            constraints=constraints)
        
        if result.success:
            coefficients = result.x
        else:
            # 回退到无约束拟合
            coeffs = np.polyfit(soc, ocv, self.poly_order)
            coefficients = coeffs[::-1]
        
        # 计算质量指标
        ocv_pred = np.polyval(coefficients[::-1], soc)
        residuals = ocv - ocv_pred
        
        rmse = np.sqrt(np.mean(residuals**2))
        mae = np.mean(np.abs(residuals))
        max_error = np.max(np.abs(residuals))
        
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((ocv - np.mean(ocv))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        return OCVFitResult(
            coefficients=coefficients,
            poly_order=self.poly_order,
            rmse=rmse,
            r_squared=r_squared,
            mae=mae,
            max_error=max_error,
            soc_min=float(soc.min()),
            soc_max=float(soc.max()),
            voltage_min=float(ocv.min()),
            voltage_max=float(ocv.max()),
            n_points=len(soc)
        )
    
    def fit_from_discharge_curves(self,
                                  cycles: List,
                                  capacity_ah: float = 2.0,
                                  r_estimate: float = 0.1,
                                  aggregate: str = 'mean') -> OCVFitResult:
        """
        从多个放电曲线拟合OCV
        
        Args:
            cycles: 放电循环列表 (需有time, voltage, current属性)
            capacity_ah: 电池容量 (Ah)
            r_estimate: 内阻估计值 (Ω)
            aggregate: 聚合方法 ('mean', 'median', 'first')
            
        Returns:
            OCVFitResult对象
        """
        from ..data.data_preprocessor import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        all_soc = []
        all_ocv = []
        
        for cycle in cycles:
            if not hasattr(cycle, 'voltage') or len(cycle.voltage) < 10:
                continue
            
            # 处理数据
            time = getattr(cycle, 'time', np.arange(len(cycle.voltage)))
            current = getattr(cycle, 'current', np.ones(len(cycle.voltage)))
            current = np.abs(current)  # 确保放电电流为正
            
            # 计算SOC
            soc = preprocessor.calculate_soc(time, current, capacity_ah)
            
            # 估算OCV: V_oc = V_terminal + I * R
            ocv = cycle.voltage + current * r_estimate
            
            all_soc.extend(soc)
            all_ocv.extend(ocv)
        
        soc = np.array(all_soc)
        ocv = np.array(all_ocv)
        
        if len(soc) < self.poly_order + 1:
            raise ValueError("数据不足以拟合OCV曲线")
        
        # 按SOC分箱聚合
        if aggregate != 'first':
            soc_bins = np.linspace(0, 1, 101)
            bin_indices = np.digitize(soc, soc_bins)
            
            soc_agg = []
            ocv_agg = []
            
            for i in range(1, len(soc_bins)):
                mask = bin_indices == i
                if np.sum(mask) > 0:
                    soc_agg.append((soc_bins[i-1] + soc_bins[i]) / 2)
                    if aggregate == 'mean':
                        ocv_agg.append(np.mean(ocv[mask]))
                    else:  # median
                        ocv_agg.append(np.median(ocv[mask]))
            
            soc = np.array(soc_agg)
            ocv = np.array(ocv_agg)
        
        return self.fit_polynomial(soc, ocv)
    
    def cross_validate(self,
                       soc: np.ndarray,
                       ocv: np.ndarray,
                       n_folds: int = 5) -> Tuple[float, float]:
        """
        交叉验证评估拟合质量
        
        Args:
            soc: SOC数据
            ocv: OCV数据
            n_folds: 折数
            
        Returns:
            (mean_rmse, std_rmse)
        """
        n = len(soc)
        indices = np.random.permutation(n)
        fold_size = n // n_folds
        
        rmse_list = []
        
        for i in range(n_folds):
            # 划分训练集和验证集
            val_idx = indices[i*fold_size:(i+1)*fold_size]
            train_idx = np.concatenate([indices[:i*fold_size], indices[(i+1)*fold_size:]])
            
            soc_train, ocv_train = soc[train_idx], ocv[train_idx]
            soc_val, ocv_val = soc[val_idx], ocv[val_idx]
            
            # 拟合
            result = self.fit_polynomial(soc_train, ocv_train)
            
            # 验证
            ocv_pred = result.predict(soc_val)
            rmse = np.sqrt(np.mean((ocv_val - ocv_pred)**2))
            rmse_list.append(rmse)
        
        return np.mean(rmse_list), np.std(rmse_list)
    
    def select_best_order(self,
                          soc: np.ndarray,
                          ocv: np.ndarray,
                          max_order: int = 7) -> Tuple[int, OCVFitResult]:
        """
        自动选择最佳多项式阶数 (基于交叉验证)
        
        Args:
            soc: SOC数据
            ocv: OCV数据
            max_order: 最大阶数
            
        Returns:
            (best_order, best_result)
        """
        best_rmse = float('inf')
        best_order = 3
        best_result = None
        
        for order in range(2, max_order + 1):
            self.poly_order = order
            try:
                mean_rmse, _ = self.cross_validate(soc, ocv)
                
                if mean_rmse < best_rmse:
                    best_rmse = mean_rmse
                    best_order = order
                    best_result = self.fit_polynomial(soc, ocv)
            except:
                continue
        
        self.poly_order = best_order
        return best_order, best_result


def demo_ocv_estimation():
    """演示OCV估计"""
    # 生成模拟数据
    np.random.seed(42)
    
    # 真实OCV曲线 (典型锂电池)
    soc_true = np.linspace(0, 1, 100)
    ocv_true = 3.0 + 1.5*soc_true - 0.8*soc_true**2 + 0.5*soc_true**3
    
    # 添加噪声和内阻压降
    noise = 0.01 * np.random.randn(len(soc_true))
    ocv_noisy = ocv_true + noise
    
    # 拟合
    estimator = OCVEstimator(poly_order=3)
    result = estimator.fit_polynomial(soc_true, ocv_noisy)
    
    print(result)
    print(f"\n真实系数: [3.0, 1.5, -0.8, 0.5]")
    print(f"估计系数: {result.coefficients}")


if __name__ == "__main__":
    demo_ocv_estimation()
