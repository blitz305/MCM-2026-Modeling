# 2026 MCM Problem A - Smartphone Battery Drain Modeling

本仓库仅保留建模程序源码、原题目材料、运行依赖和项目说明。项目主题是智能手机电池续航时间（Time-to-Empty, TTE）预测，代码覆盖 SOC 连续时间建模、功耗分解、TTE 预测、不确定性量化、敏感性分析和智能电量管理策略。

## Repository Structure

```text
.
├── README.md                 # 项目说明、目录结构、数据来源
├── requirements.txt          # Python 依赖
├── problem/                  # 原题目材料
│   ├── 2026_MCM_Problem_A.pdf
│   ├── A题讲义.docx
│   └── problem_a_text.txt
└── solution/                 # 解题程序源码
    ├── src/                  # 可复用模型源码
    │   ├── config/           # 模型参数配置
    │   ├── data/             # 数据加载、预处理、CTMC 场景估计
    │   ├── estimation/       # OCV、内阻、老化、功耗参数估计
    │   ├── models/           # 电池 SOC 动态模型和求解器
    │   ├── validation/       # 模型验证工具
    │   └── visualization/    # 绘图工具
    ├── scripts/              # 可直接运行的分析脚本
    │   ├── q1/               # Q1 SOC 模型
    │   ├── q2/               # Q2 TTE 预测与验证
    │   ├── q3/               # Q3 敏感性分析
    │   ├── q4/               # Q4 IBMS 策略仿真
    │   ├── estimation/       # 参数估计脚本
    │   ├── exploration/      # 数据探索脚本
    │   └── figures/          # 图表生成脚本
    └── tools/                # 辅助数据检查与模型验证脚本
```

## Main Scripts

- `solution/scripts/q1/run_q1_model.py`: 连续时间 SOC 衰减模型。
- `solution/scripts/q2/run_q2_complete.py`: TTE 预测、功耗分解和验证。
- `solution/scripts/q2/run_q2_monte_carlo.py`: Monte Carlo 不确定性分析。
- `solution/scripts/q3/run_q3_sensitivity.py`: 参数敏感性与假设稳健性分析。
- `solution/scripts/q4/run_q4_ibms.py`: 智能电量管理系统策略仿真。

## Data Sources

代码中使用或引用的数据来源包括：

1. **MCM 2026 Problem A**
   - 原题目材料保存在 `problem/`。

2. **NASA Battery Aging Dataset**
   - 用于 OCV-SOC 曲线、内阻估计、SOH 老化建模和电池侧验证。
   - 相关代码：`solution/src/data/nasa_aging_loader.py`、`solution/src/data/nasa_randomwalk_loader.py`、`solution/scripts/estimation/run_parameter_estimation.py`。

3. **AndroWatts Dataset**
   - 用于屏幕、CPU、网络、GPS、GPU 等手机组件功耗参数估计。
   - 相关代码：`solution/src/data/androwatts_loader.py`、`solution/src/estimation/power_estimator.py`、`solution/scripts/estimation/run_full_estimation.py`。

4. **Android Daily Use Dataset / DIB2024**
   - 用于 K-means 使用场景划分和 CTMC 用户行为转移估计。
   - 相关代码：`solution/src/data/ctmc_estimator.py`、`solution/scripts/q2/run_q2_data_driven.py`、`solution/scripts/q3/run_h6_markov_validation.py`。

外部原始数据集不随仓库上传，仓库只保留数据加载、处理和建模代码。

## Environment

建议使用 Python 3.10 或 3.11。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
