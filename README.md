# 2026 MCM Problem A - Smartphone Battery Drain Modeling

本仓库仅保留建模程序源码、原题目材料、运行依赖和项目说明。项目主题是智能手机电池续航时间（Time-to-Empty, TTE）预测，代码覆盖 SOC 连续时间建模、功耗分解、TTE 预测、不确定性量化、敏感性分析和智能电量管理策略。

## Repository Structure

```text
.
├── README.md                 # 项目说明、目录结构、数据来源
├── requirements.txt          # Python 依赖
├── 题目/                      # 原题目材料
│   ├── 2026_MCM_Problem_A.pdf
│   ├── A题讲义.docx
│   └── problem_a_text.txt
├── src/                      # 可复用模型源码
│   ├── config/               # 模型参数配置
│   ├── data/                 # 数据加载、预处理、CTMC 场景估计
│   ├── estimation/           # OCV、内阻、老化、功耗参数估计
│   ├── models/               # 电池 SOC 动态模型和求解器
│   ├── validation/           # 模型验证工具
│   └── visualization/        # 绘图工具
├── AI_tool/                  # 辅助数据检查与模型验证脚本
├── run_*.py                  # Q1-Q4 主分析脚本
├── generate_*.py             # 图表生成脚本
└── *_data*.py / *_model*.py  # 数据探索、参数估计和模型验证脚本
```

## Main Scripts

- `run_q1_model.py`: 连续时间 SOC 衰减模型。
- `run_q2_complete.py`: TTE 预测、功耗分解和验证。
- `run_q2_monte_carlo.py`: Monte Carlo 不确定性分析。
- `run_q3_sensitivity.py`: 参数敏感性与假设稳健性分析。
- `run_q4_ibms.py`: 智能电量管理系统策略仿真。

## Data Sources

代码中使用或引用的数据来源包括：

1. **MCM 2026 Problem A**
   - 原题目材料保存在 `题目/`。

2. **NASA Battery Aging Dataset**
   - 用于 OCV-SOC 曲线、内阻估计、SOH 老化建模和电池侧验证。
   - 相关代码：`src/data/nasa_aging_loader.py`、`src/data/nasa_randomwalk_loader.py`、`run_parameter_estimation.py`。

3. **AndroWatts Dataset**
   - 用于屏幕、CPU、网络、GPS、GPU 等手机组件功耗参数估计。
   - 相关代码：`src/data/androwatts_loader.py`、`src/estimation/power_estimator.py`、`run_full_estimation.py`。

4. **Android Daily Use Dataset / DIB2024**
   - 用于 K-means 使用场景划分和 CTMC 用户行为转移估计。
   - 相关代码：`src/data/ctmc_estimator.py`、`run_q2_data_driven.py`、`run_h6_markov_validation.py`。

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
