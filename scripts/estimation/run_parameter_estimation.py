"""
参数估计与模型验证主程序
========================
使用NASA电池数据集进行参数估计和模型验证

使用方法:
    python run_parameter_estimation.py
    
输出:
    1. 估计的模型参数
    2. 验证结果和可视化图表
    3. 与原始假设参数的对比
"""

import os
import sys
import numpy as np

# 添加src目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

from data import NASAAgingDataLoader, DataPreprocessor
from estimation import OCVEstimator, ResistanceEstimator, AgingEstimator
from validation import ModelValidator
from visualization.estimation_plots import (
    plot_ocv_curve, plot_resistance_model, 
    plot_aging_trajectory, plot_validation_summary, plot_model_comparison
)


def find_data_path():
    """查找NASA数据集路径"""
    base = os.path.dirname(__file__)
    
    # 可能的路径
    candidates = [
        os.path.join(base, '题目', 'NASA电池老化', 'cleaned_dataset'),
        os.path.join(base, 'NASA电池老化', 'cleaned_dataset'),
        os.path.join(base, 'data', 'NASA电池老化', 'cleaned_dataset'),
    ]
    
    for path in candidates:
        if os.path.exists(path):
            return path
    
    raise FileNotFoundError(f"找不到NASA数据集，请检查路径: {candidates}")


def run_ocv_estimation(battery_data, preprocessor):
    """
    OCV-SOC曲线估计
    
    Args:
        battery_data: BatteryData对象
        preprocessor: DataPreprocessor对象
        
    Returns:
        OCVFitResult对象
    """
    print("\n" + "="*60)
    print("步骤1: OCV-SOC曲线估计")
    print("="*60)
    
    # 从放电曲线提取OCV数据
    soc_all = []
    ocv_all = []
    
    for i, cycle in enumerate(battery_data.discharge_cycles[:10]):  # 使用前10个循环
        if len(cycle.time) < 10 or len(cycle.voltage) < 10:
            continue
            
        # 处理循环数据
        processed = preprocessor.process_cycle(
            time=cycle.time,
            voltage=cycle.voltage, 
            current=np.abs(cycle.current),  # 放电电流取绝对值
            temperature=cycle.temperature if len(cycle.temperature) > 0 else None,
            capacity_ah=cycle.capacity if cycle.capacity else 2.0
        )
        
        if processed.soc is not None and processed.voltage is not None:
            if len(processed.soc) > 1 and len(processed.voltage) > 1:
                soc_all.extend(processed.soc.tolist())
                ocv_all.extend(processed.voltage.tolist())  # 近似OCV
    
    if len(soc_all) < 10:
        print("警告: OCV数据不足，使用默认参数")
        return None, None
    
    soc_arr = np.array(soc_all)
    ocv_arr = np.array(ocv_all)
    
    # 拟合OCV曲线
    estimator = OCVEstimator(poly_order=5)
    result = estimator.fit(soc_arr, ocv_arr)
    
    print(result)
    
    return result, (soc_arr, ocv_arr)


def run_resistance_estimation(battery_data):
    """
    内阻参数估计
    
    Args:
        battery_data: BatteryData对象
        
    Returns:
        ResistanceFitResult对象
    """
    print("\n" + "="*60)
    print("步骤2: 内阻-温度模型估计")
    print("="*60)
    
    # 从阻抗数据提取
    cycles, Re_values, Rct_values = battery_data.resistance_trajectory
    
    if len(Re_values) < 3:
        print("警告: 阻抗数据不足，使用默认参数")
        return None, None
    
    # 从各循环提取温度信息 (如果有)
    temperatures = []
    resistances = []
    
    for cycle in battery_data.impedance_cycles[:50]:
        if hasattr(cycle, 'temperature') and cycle.temperature is not None:
            T = np.mean(cycle.temperature)
            if T > 0:
                temperatures.append(T)
                # 使用该循环对应的阻抗
                idx = cycle.cycle_number
                if idx < len(Re_values):
                    resistances.append(Re_values[idx])
    
    if len(temperatures) < 3:
        # 如果温度数据不足，假设室温条件
        print("温度数据不足，假设室温(25°C)条件")
        
        # 使用Re随时间变化来估计老化
        estimator = ResistanceEstimator(T_ref=298.15)
        
        # 简单模型：使用第一个Re值
        R_0 = Re_values[0] if len(Re_values) > 0 else 0.05
        
        from estimation.resistance_estimator import ResistanceFitResult
        result = ResistanceFitResult(
            R_0=R_0,
            beta_R=1000,  # 默认值
            T_ref=298.15
        )
        
        print(f"内阻 R_0 = {R_0*1000:.2f} mΩ (室温)")
        return result, None
    
    # 有温度数据，进行Arrhenius拟合
    T_arr = np.array(temperatures)
    R_arr = np.array(resistances)
    
    # 转换温度到开尔文
    if np.mean(T_arr) < 200:  # 假设是摄氏度
        T_arr = T_arr + 273.15
    
    estimator = ResistanceEstimator()
    result = estimator.fit_from_temperature_data(T_arr, R_arr)
    
    print(result)
    
    return result, (T_arr, R_arr)


def run_aging_estimation(battery_data):
    """
    老化系数估计
    
    Args:
        battery_data: BatteryData对象
        
    Returns:
        AgingFitResult对象
    """
    print("\n" + "="*60)
    print("步骤3: 老化模型估计")
    print("="*60)
    
    cycles, capacities = battery_data.capacity_trajectory
    
    if len(cycles) < 5:
        print("警告: 容量数据不足")
        return None, None
    
    print(f"容量数据点数: {len(cycles)}")
    print(f"循环范围: {cycles.min():.0f} - {cycles.max():.0f}")
    print(f"容量范围: {capacities.min():.4f} - {capacities.max():.4f} Ah")
    
    # 自动选择最佳模型
    estimator = AgingEstimator()
    best_model, result = estimator.fit_best_model(cycles, capacities)
    
    print(f"\n最佳模型: {best_model}")
    print(result)
    
    # 对比所有模型
    print("\n各模型对比:")
    print("-" * 50)
    
    results_all = []
    for model in ['linear', 'sqrt', 'power_law', 'combined']:
        try:
            estimator.model_type = model
            res = estimator.fit(cycles, capacities)
            results_all.append((model, res))
            print(f"{model:12s}: RMSE={res.rmse*1000:.2f} mAh, R²={res.r_squared:.4f}")
        except:
            pass
    
    return result, (cycles, capacities), results_all


def run_validation(battery_data, aging_result):
    """
    模型验证
    
    Args:
        battery_data: BatteryData对象
        aging_result: AgingFitResult对象
        
    Returns:
        FullValidationResult对象
    """
    print("\n" + "="*60)
    print("步骤4: 模型验证")
    print("="*60)
    
    validator = ModelValidator()
    
    # 验证老化模型
    cycles, capacities = battery_data.capacity_trajectory
    
    # 交叉验证
    estimator = AgingEstimator(model_type=aging_result.model_type)
    mean_rmse, std_rmse = validator.cross_validate_aging(
        estimator, cycles, capacities, n_folds=5
    )
    
    print(f"5折交叉验证结果:")
    print(f"  RMSE = {mean_rmse*1000:.2f} ± {std_rmse*1000:.2f} mAh")
    
    # 完整验证
    result = validator.full_validation(
        battery_data,
        aging_result=aging_result
    )
    
    print(result.summary())
    
    return result


def compare_with_assumed_params(ocv_result, resistance_result, aging_result):
    """
    与原始假设参数对比
    """
    print("\n" + "="*60)
    print("步骤5: 与假设参数对比")
    print("="*60)
    
    print("\n原始假设参数 (来自文献):")
    print("-" * 40)
    print("OCV-SOC: V_oc = 3.0 + 1.2*SOC - 0.5*SOC² + 0.3*SOC³")
    print("内阻:    R_0 = 50 mΩ, beta_R = 1500 K")
    print("老化:    gamma = 0.0001, alpha = 0.5")
    
    print("\n数据估计参数 (来自NASA数据):")
    print("-" * 40)
    
    if ocv_result:
        coeffs = ocv_result.coefficients
        poly_str = " + ".join([f"{c:.4f}*SOC^{i}" for i, c in enumerate(coeffs) if abs(c) > 1e-6])
        print(f"OCV-SOC: {poly_str[:60]}...")
    
    if resistance_result:
        print(f"内阻:    R_0 = {resistance_result.R_0*1000:.2f} mΩ, beta_R = {resistance_result.beta_R:.0f} K")
    
    if aging_result:
        print(f"老化:    模型={aging_result.model_type}")
        if aging_result.gamma_sei > 0:
            print(f"         gamma_sei = {aging_result.gamma_sei:.6f}")
        if aging_result.gamma_cycle > 0:
            print(f"         gamma_cycle = {aging_result.gamma_cycle:.6f}")
        if aging_result.model_type == 'power_law':
            print(f"         alpha = {aging_result.alpha:.3f}")


def main():
    """主程序"""
    print("="*60)
    print("NASA电池数据参数估计与模型验证")
    print("="*60)
    
    # 1. 加载数据
    try:
        data_path = find_data_path()
        print(f"\n数据路径: {data_path}")
        
        loader = NASAAgingDataLoader(data_path)
        batteries = loader.list_batteries()
        
        print(f"发现电池: {batteries}")
        
        if not batteries:
            print("错误: 未找到电池数据")
            return
        
        # 选择第一个电池进行分析
        battery_id = batteries[0]
        print(f"\n分析电池: {battery_id}")
        
        battery_data = loader.load_battery(battery_id)
        print(f"放电循环数: {len(battery_data.discharge_cycles)}")
        print(f"充电循环数: {len(battery_data.charge_cycles)}")
        print(f"阻抗循环数: {len(battery_data.impedance_cycles)}")
        
    except Exception as e:
        print(f"数据加载错误: {e}")
        print("\n使用模拟数据进行演示...")
        
        # 创建模拟数据
        demonstrate_with_simulated_data()
        return
    
    # 2. 数据预处理器
    preprocessor = DataPreprocessor(
        resample_dt=1.0,
        smooth_window=11,
        smooth_poly=3
    )
    
    # 3. OCV-SOC估计
    ocv_result = None
    try:
        ocv_result, ocv_data = run_ocv_estimation(battery_data, preprocessor)
        if ocv_result:
            plot_ocv_curve(ocv_result, measured_data=ocv_data,
                          save_path='results/ocv_fit.png')
    except Exception as e:
        print(f"OCV估计失败: {e}")
    
    # 4. 内阻估计
    resistance_result = None
    try:
        resistance_result, R_data = run_resistance_estimation(battery_data)
        if resistance_result and R_data:
            plot_resistance_model(resistance_result, measured_data=R_data,
                                 save_path='results/resistance_fit.png')
    except Exception as e:
        print(f"内阻估计失败: {e}")
    
    # 5. 老化估计
    aging_result = None
    results_all = None
    try:
        aging_result, aging_data, results_all = run_aging_estimation(battery_data)
        if aging_result:
            plot_aging_trajectory(aging_result, 
                                 cycle_range=(0, int(aging_data[0].max()*1.2)),
                                 measured_data=aging_data,
                                 save_path='results/aging_fit.png')
            
            if results_all and len(results_all) > 1:
                plot_model_comparison(results_all, aging_data,
                                     save_path='results/model_comparison.png')
    except Exception as e:
        print(f"老化估计失败: {e}")
    
    # 6. 模型验证
    try:
        if aging_result:
            validation_result = run_validation(battery_data, aging_result)
            plot_validation_summary(validation_result,
                                   save_path='results/validation_summary.png')
    except Exception as e:
        print(f"验证失败: {e}")
    
    # 7. 参数对比
    compare_with_assumed_params(ocv_result, resistance_result, aging_result)
    
    # 8. 输出估计参数供模型使用
    print("\n" + "="*60)
    print("更新后的模型参数 (可复制到parameters.py)")
    print("="*60)
    
    print("\n# OCV-SOC多项式系数")
    if ocv_result:
        print(f"OCV_COEFFS = {ocv_result.coefficients.tolist()}")
    
    print("\n# 内阻参数")
    if resistance_result:
        print(f"R_0 = {resistance_result.R_0}  # 参考内阻 (Ω)")
        print(f"BETA_R = {resistance_result.beta_R}  # 温度系数 (K)")
    
    print("\n# 老化参数")
    if aging_result:
        print(f"# 模型类型: {aging_result.model_type}")
        print(f"C_0 = {aging_result.C_0}  # 初始容量 (Ah)")
        if aging_result.gamma_sei > 0:
            print(f"GAMMA_SEI = {aging_result.gamma_sei}  # SEI老化系数")
        if aging_result.gamma_cycle > 0:
            print(f"GAMMA_CYCLE = {aging_result.gamma_cycle}  # 循环老化系数")
        if aging_result.model_type == 'power_law':
            print(f"ALPHA = {aging_result.alpha}  # 老化指数")
    
    print("\n完成!")


def demonstrate_with_simulated_data():
    """使用模拟数据演示"""
    print("\n" + "="*60)
    print("使用模拟数据演示参数估计")
    print("="*60)
    
    np.random.seed(42)
    
    # 模拟老化数据
    cycles = np.arange(0, 500, 5)
    C_0 = 2.0
    gamma = 0.0008
    alpha = 0.55
    
    capacities = C_0 * (1 - gamma * np.power(cycles + 1, alpha))
    capacities += 0.008 * np.random.randn(len(cycles))  # 添加噪声
    
    # 老化估计
    estimator = AgingEstimator(model_type='power_law')
    result = estimator.fit(cycles, capacities, C_0=C_0)
    
    print("\n真实参数:")
    print(f"  C_0 = {C_0} Ah")
    print(f"  gamma = {gamma}")
    print(f"  alpha = {alpha}")
    
    print("\n估计参数:")
    print(result)
    
    # 验证
    validator = ModelValidator()
    mean_rmse, std_rmse = validator.cross_validate_aging(
        estimator, cycles, capacities, n_folds=5
    )
    print(f"\n5折交叉验证: RMSE = {mean_rmse*1000:.2f} ± {std_rmse*1000:.2f} mAh")
    
    # 可视化
    try:
        os.makedirs('results', exist_ok=True)
        plot_aging_trajectory(result, 
                             cycle_range=(0, 600),
                             measured_data=(cycles, capacities),
                             title="模拟数据老化估计",
                             save_path='results/simulated_aging.png')
    except Exception as e:
        print(f"可视化失败 (可能缺少GUI): {e}")


if __name__ == "__main__":
    # 创建结果目录
    os.makedirs('results', exist_ok=True)
    
    main()
