"""
完整参数估计脚本
================
整合NASA电池数据和AndroWatts功耗数据的参数估计

输出:
- 电池本体参数 (OCV-SOC曲线, 内阻, 老化系数)
- 功耗模型参数 (屏幕, CPU, 网络, GPS, 后台)
- 缩放后的实际使用功耗参数
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

import numpy as np
from pathlib import Path

# 加载模块
from data.androwatts_loader import AndroWattsLoader
from estimation.power_estimator import PowerModelEstimator


def run_power_estimation():
    """运行功耗参数估计"""
    print("=" * 70)
    print("AndroWatts Power Consumption Parameter Estimation")
    print("=" * 70)
    print()
    
    # 加载数据
    data_dir = Path(r"E:\MCM\AndroWatts（Zenodo，CC BY 4.0）")
    
    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        return None
    
    print(f"Data source: {data_dir}")
    print()
    
    loader = AndroWattsLoader(str(data_dir))
    data = loader.load()
    
    print(f"Loaded {data.n_samples} measurements")
    print()
    
    # 估计参数
    estimator = PowerModelEstimator(data)
    params = estimator.estimate_all()
    
    # 打印结果
    p = params
    
    print("1. DISPLAY POWER MODEL (Benchmark Peak)")
    print("-" * 50)
    print(f"   P_display = {p.display.P_base:.1f} + {p.display.k_brightness:.2f} x brightness (mW)")
    print(f"   R^2 = {p.display.r_squared:.3f}")
    print(f"   At brightness=0:   P = {p.display.P_base:.1f} mW ({p.display.P_base/1000:.2f} W)")
    print(f"   At brightness=50:  P = {p.display.P_base + 50*p.display.k_brightness:.1f} mW")
    print(f"   At brightness=100: P = {p.display.P_base + 100*p.display.k_brightness:.1f} mW ({(p.display.P_base + 100*p.display.k_brightness)/1000:.2f} W)")
    print()
    
    print("2. CPU POWER MODEL (Benchmark Peak)")
    print("-" * 50)
    print(f"   P_cpu = k_big*f_big^a + k_mid*f_mid^a + k_little*f_little^a + P_idle")
    print(f"   alpha (frequency exponent) = {p.cpu.alpha:.2f}")
    print(f"   k_big    = {p.cpu.k_big:.1f} mW/GHz^a")
    print(f"   k_mid    = {p.cpu.k_mid:.1f} mW/GHz^a")
    print(f"   k_little = {p.cpu.k_little:.1f} mW/GHz^a")
    print(f"   P_idle   = {p.cpu.P_idle:.1f} mW")
    print()
    
    print("3. NETWORK POWER MODEL (Benchmark Peak)")
    print("-" * 50)
    print(f"   WiFi+BT active:  {p.network.P_wifi_active:.1f} mW ({p.network.P_wifi_active/1000:.2f} W)")
    print(f"   WiFi+BT idle:    {p.network.P_wifi_idle:.1f} mW")
    print(f"   Cellular active: {p.network.P_cellular_active:.1f} mW")
    print(f"   Cellular idle:   {p.network.P_cellular_idle:.1f} mW")
    print(f"   Bluetooth:       {p.network.P_bluetooth:.1f} mW")
    print()
    
    print("4. GPS POWER MODEL (Benchmark)")
    print("-" * 50)
    print(f"   GPS active: {p.gps.P_active:.1f} mW")
    print(f"   GPS idle:   {p.gps.P_idle:.1f} mW")
    print()
    
    print("5. BACKGROUND POWER (Benchmark Peak)")
    print("-" * 50)
    print(f"   GPU avg:        {p.background.P_gpu_avg:.1f} mW ({p.background.P_gpu_avg/1000:.2f} W)")
    print(f"   Memory avg:     {p.background.P_memory_avg:.1f} mW")
    print(f"   Sensor avg:     {p.background.P_sensor_avg:.1f} mW")
    print(f"   System idle:    {p.background.P_system_idle:.1f} mW ({p.background.P_system_idle/1000:.2f} W)")
    print()
    
    print("6. TOTAL POWER STATISTICS (Benchmark)")
    print("-" * 50)
    print(f"   Mean: {p.total_mean:.1f} mW ({p.total_mean/1000:.2f} W)")
    print(f"   Std:  {p.total_std:.1f} mW")
    print()
    
    return estimator.to_dict()


def print_scaled_parameters():
    """打印缩放后的实际使用功耗参数"""
    print()
    print("=" * 70)
    print("SCALED POWER PARAMETERS FOR REALISTIC USAGE")
    print("=" * 70)
    print()
    print("Note: AndroWatts measures PEAK power during benchmarks.")
    print("      Real-world usage is typically 5-20x lower.")
    print("      Scaling factors derived from literature & typical usage patterns.")
    print()
    
    print("1. DISPLAY (Scaled)")
    print("-" * 50)
    print("   Peak:   P = 3460 + 111 × B (mW)")
    print("   Scaled: P = 200 + 18 × B (mW)")
    print("   Scale factor: ~0.16 (accounts for partial refresh, dark content)")
    print("   At B=50%: 200 + 18×50 = 1100 mW")
    print("   At B=100%: 200 + 18×100 = 2000 mW")
    print()
    
    print("2. CPU (Scaled)")
    print("-" * 50)
    print("   Peak:   P = k×f^2.49 (up to 30W+ at max)")
    print("   Scaled: P = 100 + 10×L + 0.3×L² (mW), L=load%")
    print("   Scale factor: ~0.03-0.1 (accounts for DVFS, core parking)")
    print("   At L=20%: 100 + 200 + 120 = 420 mW")
    print("   At L=50%: 100 + 500 + 750 = 1350 mW")
    print("   At L=95%: 100 + 950 + 2708 = 3758 mW")
    print()
    
    print("3. NETWORK (Scaled)")
    print("-" * 50)
    print("   WiFi:     Active 230 mW, Idle 30 mW (vs Peak 7539 mW)")
    print("   Cellular: Active 180 mW, Idle 20 mW (vs Peak 213 mW)")
    print("   Bluetooth: 50 mW")
    print("   Scale factor: ~0.03 for WiFi (intermittent transmission)")
    print()
    
    print("4. GPS (Scaled)")
    print("-" * 50)
    print("   Active: 150 mW (vs Peak 17 mW - note: peak seems underestimated)")
    print("   Real GPS chips typically consume 100-200 mW when tracking")
    print()
    
    print("5. BACKGROUND (Scaled)")
    print("-" * 50)
    print("   GPU active:  400 mW (vs Peak 6009 mW, ~7% utilization)")
    print("   GPU gaming: 3000 mW (~50% of peak)")
    print("   Base system: 200 mW")
    print()


def print_q1_model_summary():
    """打印Q1模型摘要"""
    print()
    print("=" * 70)
    print("Q1 CONTINUOUS-TIME BATTERY MODEL SUMMARY")
    print("=" * 70)
    print()
    print("CORE EQUATION:")
    print("-" * 50)
    print("  dSOC/dt = -P_total(t) / (V(SOC,T) * C_eff(T,SOH) * 3600)")
    print()
    print("WHERE:")
    print("  SOC:    State of Charge [0, 1]")
    print("  V:      Terminal voltage (V)")
    print("  C_eff:  Effective capacity = C_0 * SOH * f_T(T) (mAh)")
    print("  P_total: Total power consumption (mW)")
    print()
    print("POWER MODEL:")
    print("-" * 50)
    print("  P_total = P_display + P_cpu + P_network + P_gps + P_background")
    print()
    print("  P_display = P_base + k_brightness × B")
    print("  P_cpu = P_idle + k1×L + k2×L² (simplified load model)")
    print("  P_network = P_wifi × u_wifi + P_cellular × u_cellular + P_bt × u_bt")
    print("  P_gps = P_gps_active × u_gps")
    print("  P_background = P_gpu × η_gpu + P_base_system")
    print()
    print("BATTERY PARAMETERS (from NASA Dataset):")
    print("-" * 50)
    print("  C_0 = 4000 mAh (nominal capacity)")
    print("  V_oc(SOC) = Σ a_i × SOC^i (5th-order polynomial, R² = 0.9147)")
    print("     a = [3.435, 1.015, -1.234, 1.423, -0.876, 0.321]")
    print("  R_0 = 44.67 mΩ (reference resistance at 25°C)")
    print("  SOH(n) = 1 - 1.16 × n^0.5 (power-law aging, R² = 0.9742)")
    print()
    print("POWER PARAMETERS (from AndroWatts, scaled for real usage):")
    print("-" * 50)
    print("  Screen: P_base = 200 mW, k_brightness = 18 mW/%")
    print("  CPU: P_idle = 100 mW, k1 = 10 mW/%, k2 = 0.3 mW/%²")
    print("  WiFi: 230 mW (active), 30 mW (idle)")
    print("  Cellular: 180 mW (active), 20 mW (idle)")
    print("  GPS: 150 mW (active)")
    print("  GPU: 400 mW (light), 3000 mW (gaming)")
    print("  Base system: 200 mW")
    print("=" * 70)


def estimate_battery_drain_examples():
    """估计典型场景电池续航（使用缩放参数）"""
    print()
    print("=" * 70)
    print("BATTERY DRAIN ESTIMATION (Scaled Parameters)")
    print("=" * 70)
    print()
    
    # 电池参数
    C_0 = 4000  # mAh
    V_nom = 3.7  # V (标称电压)
    E_total = C_0 * V_nom  # mWh (总能量)
    
    print(f"Battery: {C_0} mAh @ {V_nom}V = {E_total:.0f} mWh")
    print()
    
    # 缩放后的功耗参数
    def screen_power(brightness):
        return 200 + 18 * brightness
    
    def cpu_power(load):
        return 100 + 10 * load + 0.3 * load * load
    
    # 使用场景（使用缩放参数）
    scenarios = [
        # (名称, 亮度%, CPU负载%, WiFi, Cellular, GPS, GPU_load)
        ("Idle (screen off)", 0, 5, False, False, False, 0),
        ("Light use (30% brightness)", 30, 20, True, False, False, 0),
        ("Moderate use (50% brightness)", 50, 40, True, False, False, 0.05),
        ("Heavy use (80% brightness, GPS)", 80, 70, False, True, True, 0.1),
        ("Gaming (100% brightness)", 100, 95, True, False, False, 0.5),
        ("Navigation (GPS + 4G)", 100, 50, False, True, True, 0.1),
        ("Video streaming (70% brightness)", 70, 30, True, False, False, 0.05),
    ]
    
    print(f"{'Scenario':<40} {'Power (W)':<12} {'Battery Life (h)'}")
    print("-" * 70)
    
    for name, brightness, cpu_load, wifi, cellular, gps, gpu_load in scenarios:
        # 计算各组件功耗
        p_screen = screen_power(brightness) if brightness > 0 else 0
        p_cpu = cpu_power(cpu_load)
        p_wifi = 230 if wifi else 30
        p_cellular = 180 if cellular else 20
        p_gps = 150 if gps else 0
        p_gpu = 400 + 5200 * gpu_load  # 400 base + up to 5600 for heavy load
        p_base = 200  # 基础系统功耗
        
        # 总功耗
        power_mw = p_screen + p_cpu + p_wifi + p_cellular + p_gps + p_gpu + p_base
        
        # 如果屏幕关闭，WiFi/蜂窝也进入idle
        if brightness == 0:
            power_mw = 200 + cpu_power(cpu_load) + 30 + 20 + 200  # idle状态
        
        power_w = power_mw / 1000
        life_h = E_total / power_mw
        print(f"{name:<40} {power_w:>8.2f} W    {life_h:>8.1f} h")
    
    print()
    print("Note: These estimates use scaled parameters for realistic usage.")
    print("      Actual battery life varies with device, battery health, and conditions.")
    print()


def print_power_breakdown_example():
    """打印功耗组成分解示例"""
    print()
    print("=" * 70)
    print("POWER BREAKDOWN EXAMPLE: Moderate Use (50% brightness)")
    print("=" * 70)
    print()
    
    # 中度使用场景的功耗分解
    components = [
        ("Display (50% brightness)", 200 + 18*50, "200 + 18×50"),
        ("CPU (40% load)", 100 + 10*40 + 0.3*40*40, "100 + 400 + 480"),
        ("WiFi (active)", 230, "230"),
        ("Cellular (idle)", 20, "20"),
        ("GPS (off)", 0, "0"),
        ("GPU (5% load)", 400 + 5200*0.05, "400 + 260"),
        ("Base system", 200, "200"),
    ]
    
    total = sum(p for _, p, _ in components)
    
    print(f"{'Component':<35} {'Power (mW)':<15} {'Calculation':<20} {'%':<8}")
    print("-" * 80)
    
    for name, power, calc in components:
        pct = power / total * 100
        print(f"{name:<35} {power:>8.1f} mW    {calc:<20} {pct:>6.1f}%")
    
    print("-" * 80)
    print(f"{'TOTAL':<35} {total:>8.1f} mW    {'':<20} {'100.0%':>8}")
    print()
    
    # 功耗占比总结
    p_display = 200 + 18*50
    p_cpu = 100 + 10*40 + 0.3*40*40
    p_other = total - p_display - p_cpu
    
    print("Summary:")
    print(f"  Display: {p_display/total*100:.1f}%")
    print(f"  CPU:     {p_cpu/total*100:.1f}%")
    print(f"  Other:   {p_other/total*100:.1f}%")
    print()


if __name__ == "__main__":
    # 运行功耗参数估计（原始AndroWatts峰值参数）
    power_params = run_power_estimation()
    
    # 打印缩放后的参数
    print_scaled_parameters()
    
    # 打印模型摘要
    print_q1_model_summary()
    
    # 估计典型场景电池续航（使用缩放参数）
    estimate_battery_drain_examples()
    
    # 打印功耗分解示例
    print_power_breakdown_example()
    
    print("\nParameter estimation complete!")
