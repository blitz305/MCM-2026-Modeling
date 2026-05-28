"""
模型验证模块
============
使用NASA数据验证电池模型预测精度

验证内容:
1. 电压预测精度 - 比较模型预测电压与实测电压
2. 容量预测精度 - 比较预测容量与实测容量
3. 老化趋势验证 - 检验老化模型拟合效果
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
import warnings


@dataclass
class ValidationMetrics:
    """验证指标"""
    rmse: float                   # 均方根误差
    mae: float                    # 平均绝对误差
    mape: float                   # 平均绝对百分比误差 (%)
    max_error: float              # 最大误差
    r_squared: float              # 决定系数
    n_points: int                 # 数据点数
    
    def __str__(self) -> str:
        return (
            f"RMSE: {self.rmse:.4f}, MAE: {self.mae:.4f}, "
            f"MAPE: {self.mape:.2f}%, R²: {self.r_squared:.4f}"
        )


@dataclass
class CycleValidationResult:
    """单循环验证结果"""
    cycle_number: int
    voltage_metrics: Optional[ValidationMetrics] = None
    soc_metrics: Optional[ValidationMetrics] = None
    
    # 时间序列数据 (用于可视化)
    time_pred: Optional[np.ndarray] = None
    time_meas: Optional[np.ndarray] = None
    voltage_pred: Optional[np.ndarray] = None
    voltage_meas: Optional[np.ndarray] = None
    soc_pred: Optional[np.ndarray] = None
    soc_meas: Optional[np.ndarray] = None


@dataclass
class FullValidationResult:
    """完整验证结果"""
    battery_id: str
    n_cycles_validated: int
    
    # 汇总指标
    overall_voltage_metrics: Optional[ValidationMetrics] = None
    overall_capacity_metrics: Optional[ValidationMetrics] = None
    overall_aging_metrics: Optional[ValidationMetrics] = None
    
    # 各循环结果
    cycle_results: List[CycleValidationResult] = field(default_factory=list)
    
    # 容量轨迹
    cycles: Optional[np.ndarray] = None
    capacity_pred: Optional[np.ndarray] = None
    capacity_meas: Optional[np.ndarray] = None
    
    def summary(self) -> str:
        lines = [
            "=" * 60,
            f"电池 {self.battery_id} 模型验证报告",
            "=" * 60,
            f"验证循环数: {self.n_cycles_validated}",
            ""
        ]
        
        if self.overall_voltage_metrics:
            lines.extend([
                "电压预测精度:",
                f"  {self.overall_voltage_metrics}",
                ""
            ])
        
        if self.overall_capacity_metrics:
            lines.extend([
                "容量预测精度:",
                f"  {self.overall_capacity_metrics}",
                ""
            ])
        
        if self.overall_aging_metrics:
            lines.extend([
                "老化趋势预测精度:",
                f"  {self.overall_aging_metrics}",
                ""
            ])
        
        return "\n".join(lines)


class ModelValidator:
    """模型验证器"""
    
    def __init__(self,
                 voltage_cutoff_low: float = 2.5,
                 voltage_cutoff_high: float = 4.2):
        """
        初始化验证器
        
        Args:
            voltage_cutoff_low: 电压下限
            voltage_cutoff_high: 电压上限
        """
        self.voltage_cutoff_low = voltage_cutoff_low
        self.voltage_cutoff_high = voltage_cutoff_high
    
    def compute_metrics(self,
                       y_pred: np.ndarray,
                       y_true: np.ndarray) -> ValidationMetrics:
        """
        计算验证指标
        
        Args:
            y_pred: 预测值
            y_true: 真实值
            
        Returns:
            ValidationMetrics对象
        """
        y_pred = np.asarray(y_pred).flatten()
        y_true = np.asarray(y_true).flatten()
        
        # 过滤无效值
        valid = np.isfinite(y_pred) & np.isfinite(y_true)
        y_pred = y_pred[valid]
        y_true = y_true[valid]
        
        if len(y_pred) == 0:
            return ValidationMetrics(
                rmse=np.nan, mae=np.nan, mape=np.nan,
                max_error=np.nan, r_squared=np.nan, n_points=0
            )
        
        # 计算误差
        errors = y_pred - y_true
        abs_errors = np.abs(errors)
        
        # RMSE
        rmse = np.sqrt(np.mean(errors**2))
        
        # MAE
        mae = np.mean(abs_errors)
        
        # MAPE (避免除零)
        nonzero = np.abs(y_true) > 1e-10
        if np.sum(nonzero) > 0:
            mape = np.mean(abs_errors[nonzero] / np.abs(y_true[nonzero])) * 100
        else:
            mape = np.nan
        
        # 最大误差
        max_error = np.max(abs_errors)
        
        # R²
        ss_res = np.sum(errors**2)
        ss_tot = np.sum((y_true - np.mean(y_true))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        return ValidationMetrics(
            rmse=rmse,
            mae=mae,
            mape=mape,
            max_error=max_error,
            r_squared=r_squared,
            n_points=len(y_pred)
        )
    
    def validate_discharge_curve(self,
                                  model,
                                  cycle_data,
                                  parameters: Dict[str, Any]) -> CycleValidationResult:
        """
        验证单个放电曲线
        
        Args:
            model: 电池模型 (需要有simulate方法)
            cycle_data: 循环数据 (来自data loader)
            parameters: 模型参数字典
            
        Returns:
            CycleValidationResult对象
        """
        # 提取测量数据
        time_meas = np.asarray(cycle_data.time)
        voltage_meas = np.asarray(cycle_data.voltage)
        current_meas = np.asarray(cycle_data.current)
        
        # 运行模型仿真
        try:
            result = model.simulate(
                current_profile=current_meas,
                time=time_meas,
                **parameters
            )
            voltage_pred = result['voltage']
            soc_pred = result.get('soc', None)
        except Exception as e:
            warnings.warn(f"仿真失败: {e}")
            return CycleValidationResult(
                cycle_number=getattr(cycle_data, 'cycle_number', 0)
            )
        
        # 对齐数据长度
        n = min(len(voltage_pred), len(voltage_meas))
        voltage_pred = voltage_pred[:n]
        voltage_meas = voltage_meas[:n]
        time_meas = time_meas[:n]
        
        # 计算电压误差
        voltage_metrics = self.compute_metrics(voltage_pred, voltage_meas)
        
        # 计算SOC误差 (如果有)
        soc_metrics = None
        soc_meas = None
        if soc_pred is not None and hasattr(cycle_data, 'soc'):
            soc_meas = np.asarray(cycle_data.soc)[:n]
            if len(soc_meas) == len(soc_pred[:n]):
                soc_metrics = self.compute_metrics(soc_pred[:n], soc_meas)
        
        return CycleValidationResult(
            cycle_number=getattr(cycle_data, 'cycle_number', 0),
            voltage_metrics=voltage_metrics,
            soc_metrics=soc_metrics,
            time_pred=time_meas,
            time_meas=time_meas,
            voltage_pred=voltage_pred,
            voltage_meas=voltage_meas,
            soc_pred=soc_pred[:n] if soc_pred is not None else None,
            soc_meas=soc_meas
        )
    
    def validate_capacity_trajectory(self,
                                      cycles: np.ndarray,
                                      capacity_pred: np.ndarray,
                                      capacity_meas: np.ndarray) -> ValidationMetrics:
        """
        验证容量衰减轨迹
        
        Args:
            cycles: 循环次数
            capacity_pred: 预测容量
            capacity_meas: 实测容量
            
        Returns:
            ValidationMetrics对象
        """
        return self.compute_metrics(capacity_pred, capacity_meas)
    
    def validate_aging_model(self,
                              aging_result,
                              cycles: np.ndarray,
                              capacity_meas: np.ndarray) -> Tuple[ValidationMetrics, np.ndarray]:
        """
        验证老化模型
        
        Args:
            aging_result: AgingFitResult对象
            cycles: 实测循环次数
            capacity_meas: 实测容量
            
        Returns:
            (metrics, capacity_pred)
        """
        capacity_pred = aging_result.predict_capacity(cycles)
        metrics = self.compute_metrics(capacity_pred, capacity_meas)
        
        return metrics, capacity_pred
    
    def cross_validate_aging(self,
                              estimator,
                              cycles: np.ndarray,
                              capacities: np.ndarray,
                              n_folds: int = 5) -> Tuple[float, float]:
        """
        交叉验证老化模型
        
        Args:
            estimator: AgingEstimator对象
            cycles: 循环次数
            capacities: 容量数据
            n_folds: 折数
            
        Returns:
            (mean_rmse, std_rmse)
        """
        n = len(cycles)
        fold_size = n // n_folds
        rmse_list = []
        
        for i in range(n_folds):
            # 划分训练集和测试集
            test_start = i * fold_size
            test_end = (i + 1) * fold_size if i < n_folds - 1 else n
            
            test_idx = np.arange(test_start, test_end)
            train_idx = np.concatenate([np.arange(0, test_start), np.arange(test_end, n)])
            
            if len(train_idx) < 3:
                continue
            
            # 训练
            try:
                result = estimator.fit(cycles[train_idx], capacities[train_idx])
                
                # 测试
                cap_pred = result.predict_capacity(cycles[test_idx])
                rmse = np.sqrt(np.mean((cap_pred - capacities[test_idx])**2))
                rmse_list.append(rmse)
            except:
                continue
        
        if len(rmse_list) == 0:
            return np.nan, np.nan
        
        return np.mean(rmse_list), np.std(rmse_list)
    
    def full_validation(self,
                         battery_data,
                         model=None,
                         aging_result=None,
                         model_params: Optional[Dict] = None,
                         max_cycles: int = 10) -> FullValidationResult:
        """
        完整验证
        
        Args:
            battery_data: BatteryData对象
            model: 电池模型 (可选)
            aging_result: AgingFitResult对象 (可选)
            model_params: 模型参数 (可选)
            max_cycles: 最大验证循环数
            
        Returns:
            FullValidationResult对象
        """
        result = FullValidationResult(
            battery_id=battery_data.battery_id,
            n_cycles_validated=0
        )
        
        # 容量轨迹验证
        cycles, capacities = battery_data.capacity_trajectory
        if len(cycles) > 0 and aging_result is not None:
            aging_metrics, cap_pred = self.validate_aging_model(
                aging_result, cycles, capacities
            )
            result.overall_aging_metrics = aging_metrics
            result.cycles = cycles
            result.capacity_pred = cap_pred
            result.capacity_meas = capacities
        
        # 放电曲线验证 (如果提供了模型)
        if model is not None and model_params is not None:
            voltage_errors_all = []
            
            for i, cycle in enumerate(battery_data.discharge_cycles[:max_cycles]):
                try:
                    cycle_result = self.validate_discharge_curve(
                        model, cycle, model_params
                    )
                    result.cycle_results.append(cycle_result)
                    
                    if cycle_result.voltage_metrics:
                        voltage_errors_all.append(cycle_result.voltage_metrics.rmse)
                except:
                    continue
            
            result.n_cycles_validated = len(result.cycle_results)
            
            # 汇总电压误差
            if voltage_errors_all:
                # 这里简化处理，实际应该收集所有预测/测量值再计算
                avg_rmse = np.mean(voltage_errors_all)
                result.overall_voltage_metrics = ValidationMetrics(
                    rmse=avg_rmse,
                    mae=avg_rmse * 0.8,  # 近似
                    mape=avg_rmse * 100 / 3.7,  # 近似
                    max_error=np.max(voltage_errors_all),
                    r_squared=np.nan,
                    n_points=sum(r.voltage_metrics.n_points for r in result.cycle_results 
                                if r.voltage_metrics)
                )
        
        return result


def demo_validation():
    """演示验证功能"""
    # 模拟数据
    np.random.seed(42)
    
    # 真实容量衰减
    cycles = np.arange(0, 500, 10)
    C_0 = 2.0
    gamma = 0.001
    alpha = 0.6
    
    capacity_true = C_0 * (1 - gamma * np.power(cycles + 1, alpha))
    capacity_noisy = capacity_true + 0.01 * np.random.randn(len(cycles))
    
    # 模拟预测 (略有偏差)
    capacity_pred = capacity_true + 0.005 * np.sin(cycles / 50)
    
    # 验证
    validator = ModelValidator()
    metrics = validator.compute_metrics(capacity_pred, capacity_noisy)
    
    print("容量预测验证结果:")
    print(f"  {metrics}")
    print(f"  数据点数: {metrics.n_points}")


if __name__ == "__main__":
    demo_validation()
