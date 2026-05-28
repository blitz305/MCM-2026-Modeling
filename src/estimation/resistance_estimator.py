"""
内阻参数估计器
==============
从阻抗测量数据估计内阻参数

模型形式:
    R(T) = R_0 * exp[beta_R * (1/T - 1/T_ref)]   (Arrhenius关系)
    
其中:
    R_0: 参考温度下的内阻 (Ω)
    beta_R: 温度系数 (K)
    T_ref: 参考温度 (K), 通常298.15K (25°C)
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict
from scipy.optimize import curve_fit, least_squares
import warnings


@dataclass
class ResistanceFitResult:
    """内阻拟合结果"""
    R_0: float                    # 参考温度内阻 (Ω)
    beta_R: float                 # Arrhenius系数 (K)
    T_ref: float                  # 参考温度 (K)
    
    # 额外的阻抗参数
    Re: Optional[float] = None    # 平均电解液电阻 (Ω)
    Rct: Optional[float] = None   # 平均电荷转移电阻 (Ω)
    
    # 拟合质量
    rmse: float = 0.0             # 均方根误差 (Ω)
    r_squared: float = 0.0        # 决定系数
    n_points: int = 0             # 数据点数
    
    # 置信区间 (95%)
    R_0_ci: Tuple[float, float] = (0.0, 0.0)
    beta_R_ci: Tuple[float, float] = (0.0, 0.0)
    
    def predict(self, T: float) -> float:
        """预测给定温度下的内阻"""
        return self.R_0 * np.exp(self.beta_R * (1/T - 1/self.T_ref))
    
    def predict_celsius(self, T_celsius: float) -> float:
        """预测给定摄氏温度下的内阻"""
        return self.predict(T_celsius + 273.15)
    
    def __str__(self) -> str:
        lines = [
            "内阻拟合结果",
            "=" * 40,
            f"R_0 (25°C): {self.R_0*1000:.2f} mΩ",
            f"beta_R: {self.beta_R:.1f} K",
            f"T_ref: {self.T_ref:.2f} K ({self.T_ref-273.15:.1f}°C)",
            "",
            f"不同温度下的内阻:",
            f"  -10°C: {self.predict_celsius(-10)*1000:.2f} mΩ",
            f"    0°C: {self.predict_celsius(0)*1000:.2f} mΩ",
            f"   25°C: {self.predict_celsius(25)*1000:.2f} mΩ",
            f"   40°C: {self.predict_celsius(40)*1000:.2f} mΩ",
            "",
            f"拟合质量:",
            f"  RMSE: {self.rmse*1000:.3f} mΩ",
            f"  R²: {self.r_squared:.4f}",
            f"  数据点数: {self.n_points}"
        ]
        
        if self.Re is not None:
            lines.insert(4, f"Re (电解液): {self.Re*1000:.2f} mΩ")
        if self.Rct is not None:
            lines.insert(5 if self.Re else 4, f"Rct (电荷转移): {self.Rct*1000:.2f} mΩ")
        
        return "\n".join(lines)


class ResistanceEstimator:
    """内阻参数估计器"""
    
    def __init__(self, T_ref: float = 298.15):
        """
        初始化估计器
        
        Args:
            T_ref: 参考温度 (K), 默认25°C
        """
        self.T_ref = T_ref
    
    @staticmethod
    def arrhenius_model(T: np.ndarray, R_0: float, beta_R: float, T_ref: float = 298.15) -> np.ndarray:
        """Arrhenius内阻模型"""
        return R_0 * np.exp(beta_R * (1/T - 1/T_ref))
    
    def fit_from_temperature_data(self,
                                   temperature: np.ndarray,
                                   resistance: np.ndarray,
                                   temp_unit: str = 'C') -> ResistanceFitResult:
        """
        从温度-内阻数据拟合Arrhenius参数
        
        Args:
            temperature: 温度数据
            resistance: 内阻数据 (Ω)
            temp_unit: 温度单位 ('C' 或 'K')
            
        Returns:
            ResistanceFitResult对象
        """
        T = np.asarray(temperature).flatten()
        R = np.asarray(resistance).flatten()
        
        # 转换为开尔文
        if temp_unit.upper() == 'C':
            T = T + 273.15
        
        # 过滤有效数据
        valid = np.isfinite(T) & np.isfinite(R) & (T > 0) & (R > 0)
        T = T[valid]
        R = R[valid]
        
        if len(T) < 2:
            raise ValueError("数据点数不足")
        
        # 线性化拟合: ln(R) = ln(R_0) + beta_R * (1/T - 1/T_ref)
        # y = a + b*x, where x = 1/T - 1/T_ref
        x = 1/T - 1/self.T_ref
        y = np.log(R)
        
        # 线性回归
        n = len(x)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        
        beta_R = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean)**2)
        ln_R_0 = y_mean - beta_R * x_mean
        R_0 = np.exp(ln_R_0)
        
        # 计算拟合质量
        R_pred = self.arrhenius_model(T, R_0, beta_R, self.T_ref)
        residuals = R - R_pred
        
        rmse = np.sqrt(np.mean(residuals**2))
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((R - np.mean(R))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        # 计算置信区间
        if n > 2:
            se_beta = np.sqrt(ss_res / (n-2) / np.sum((x - x_mean)**2))
            t_val = 2.0  # 近似95%置信区间
            beta_R_ci = (beta_R - t_val*se_beta, beta_R + t_val*se_beta)
            
            se_ln_R0 = se_beta * np.sqrt(1/n + x_mean**2 / np.sum((x - x_mean)**2))
            R_0_ci = (np.exp(ln_R_0 - t_val*se_ln_R0), np.exp(ln_R_0 + t_val*se_ln_R0))
        else:
            beta_R_ci = (beta_R, beta_R)
            R_0_ci = (R_0, R_0)
        
        return ResistanceFitResult(
            R_0=R_0,
            beta_R=beta_R,
            T_ref=self.T_ref,
            rmse=rmse,
            r_squared=r_squared,
            n_points=len(T),
            R_0_ci=R_0_ci,
            beta_R_ci=beta_R_ci
        )
    
    def fit_from_impedance_data(self,
                                 impedance_cycles: List,
                                 use_re: bool = True,
                                 use_rct: bool = True) -> ResistanceFitResult:
        """
        从阻抗测量循环数据估计内阻
        
        Args:
            impedance_cycles: 阻抗循环列表 (需有Re, Rct, ambient_temperature属性)
            use_re: 使用电解液电阻
            use_rct: 使用电荷转移电阻
            
        Returns:
            ResistanceFitResult对象
        """
        temps = []
        resistances = []
        re_values = []
        rct_values = []
        
        for cycle in impedance_cycles:
            T = getattr(cycle, 'ambient_temperature', None)
            Re = getattr(cycle, 'Re', None)
            Rct = getattr(cycle, 'Rct', None)
            
            if T is None:
                continue
            
            # 计算总内阻
            R_total = 0
            if use_re and Re is not None and np.isfinite(Re):
                R_total += Re
                re_values.append(Re)
            if use_rct and Rct is not None and np.isfinite(Rct):
                R_total += Rct
                rct_values.append(Rct)
            
            if R_total > 0:
                temps.append(T)
                resistances.append(R_total)
        
        if len(temps) < 2:
            # 数据不足,使用默认值
            return ResistanceFitResult(
                R_0=0.1,
                beta_R=3000.0,
                T_ref=self.T_ref,
                Re=np.mean(re_values) if re_values else None,
                Rct=np.mean(rct_values) if rct_values else None,
                n_points=len(temps)
            )
        
        # 拟合温度依赖关系
        result = self.fit_from_temperature_data(
            np.array(temps),
            np.array(resistances),
            temp_unit='C'
        )
        
        # 添加阻抗分量信息
        result.Re = np.mean(re_values) if re_values else None
        result.Rct = np.mean(rct_values) if rct_values else None
        
        return result
    
    def estimate_from_discharge_curve(self,
                                       voltage: np.ndarray,
                                       current: np.ndarray,
                                       soc: np.ndarray,
                                       ocv_func=None) -> float:
        """
        从放电曲线估计内阻
        使用: R = (V_oc - V_terminal) / I
        
        Args:
            voltage: 端电压序列 (V)
            current: 放电电流序列 (A, 正值)
            soc: SOC序列
            ocv_func: OCV函数 V_oc = f(SOC)
            
        Returns:
            估计的内阻 (Ω)
        """
        if ocv_func is None:
            # 默认OCV函数
            def ocv_func(s):
                return 3.0 + 1.2 * s
        
        voltage = np.asarray(voltage)
        current = np.asarray(current)
        soc = np.asarray(soc)
        
        # 过滤有效数据
        valid = (current > 0.1) & np.isfinite(voltage) & np.isfinite(soc)
        
        if np.sum(valid) < 10:
            return 0.1  # 默认值
        
        V = voltage[valid]
        I = current[valid]
        S = soc[valid]
        
        # 计算OCV
        V_oc = ocv_func(S)
        
        # 估计内阻: R = (V_oc - V) / I
        R_estimates = (V_oc - V) / I
        
        # 过滤异常值
        R_estimates = R_estimates[(R_estimates > 0) & (R_estimates < 1)]
        
        if len(R_estimates) > 0:
            return np.median(R_estimates)
        else:
            return 0.1
    
    def estimate_from_pulse(self,
                            voltage: np.ndarray,
                            current: np.ndarray,
                            time: np.ndarray,
                            pulse_start_idx: int,
                            method: str = 'ohmic') -> Dict[str, float]:
        """
        从脉冲响应估计内阻
        
        Args:
            voltage: 电压序列
            current: 电流序列
            time: 时间序列
            pulse_start_idx: 脉冲开始索引
            method: 'ohmic' (纯欧姆) 或 'rc' (RC模型)
            
        Returns:
            {'R0': 瞬时电阻, 'R1': 极化电阻, 'tau': 时间常数}
        """
        V = np.asarray(voltage)
        I = np.asarray(current)
        t = np.asarray(time)
        
        # 脉冲前后的电压跳变
        V_before = V[pulse_start_idx - 1] if pulse_start_idx > 0 else V[0]
        V_after_instant = V[pulse_start_idx]
        
        I_before = I[pulse_start_idx - 1] if pulse_start_idx > 0 else 0
        I_after = I[pulse_start_idx]
        
        delta_I = I_after - I_before
        
        if abs(delta_I) < 0.01:
            return {'R0': 0.1, 'R1': 0.0, 'tau': 1.0}
        
        # 瞬时电阻
        R0 = abs(V_before - V_after_instant) / abs(delta_I)
        
        if method == 'ohmic':
            return {'R0': R0, 'R1': 0.0, 'tau': 1.0}
        
        # RC模型拟合
        # 寻找脉冲稳定后的电压
        pulse_duration = 10  # 假设脉冲持续10秒
        end_idx = min(pulse_start_idx + int(pulse_duration / (t[1] - t[0])), len(V) - 1)
        V_steady = V[end_idx]
        
        # 总电阻
        R_total = abs(V_before - V_steady) / abs(delta_I)
        R1 = R_total - R0
        
        # 时间常数估计 (简化)
        tau = 1.0  # 默认1秒
        
        return {'R0': R0, 'R1': max(0, R1), 'tau': tau}


def demo_resistance_estimation():
    """演示内阻估计"""
    np.random.seed(42)
    
    # 模拟不同温度下的内阻数据
    # 真实参数: R_0 = 0.1Ω, beta_R = 3000K
    T_true = np.array([0, 10, 20, 25, 30, 40]) + 273.15
    R_0_true = 0.1
    beta_R_true = 3000
    
    R_true = R_0_true * np.exp(beta_R_true * (1/T_true - 1/298.15))
    R_noisy = R_true * (1 + 0.05 * np.random.randn(len(T_true)))
    
    # 拟合
    estimator = ResistanceEstimator()
    result = estimator.fit_from_temperature_data(T_true - 273.15, R_noisy, temp_unit='C')
    
    print(result)
    print(f"\n真实参数: R_0 = {R_0_true*1000:.2f} mΩ, beta_R = {beta_R_true} K")


if __name__ == "__main__":
    demo_resistance_estimation()
