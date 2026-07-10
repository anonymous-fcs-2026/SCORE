# SCORE: Single-pass Curvature-guided ODE Routing

本仓库是论文 **SCORE: Single-pass Curvature-guided ODE Routing for Efficient Irregular Multivariate Time Series Forecasting** 的实验代码。SCORE 面向不规则多变量时间序列预测（Irregular Multivariate Time Series Forecasting, IMTS），核心思想是将一次变量级 Neural ODE 前向积分得到的连续隐轨迹，复用为时间分片、变量路由和层级精细化的结构先验。

论文提出的整体范式可以概括为 **One Pass, Three Bonuses**：一次 ODE 轨迹建模，同时产生三个结构收益，而不是只把 ODE 用作插值或最终预测模块。

## 方法概览

现实场景中的多变量时间序列通常存在非均匀采样、变量间异步观测、缺失值和传感器频率差异。传统固定网格或固定 patch 方法容易在稀疏区域生成空 patch，也可能在密集区域切断关键局部突变。SCORE 利用连续隐轨迹的几何信息解决这一问题。

SCORE 包含三个核心模块：

1. **Curvature-guided Adaptive Patching (CAP)**
   - 从变量级 ODE 隐轨迹中提取曲率信息。
   - 高曲率区域生成更短、更密集的 patch，用于保留局部突变。
   - 平稳区域生成更长的 patch，用于减少冗余 token 和注意力计算。

2. **Variable-level Hard Isolation**
   - 基于曲率引导的动态路由，将变量分配到物理动态相似的变量组。
   - 构造变量级硬隔离掩码 `M_var`，限制不同组变量之间的无效注意力交互。
   - 缓解不同量纲、不同幅值变量之间的信息污染和误差放大。

3. **Unidirectional Refinement**
   - 构造单向层级精细化掩码 `M_ref`。
   - 只允许宏观低频表示指导微观高频 patch，避免局部异常反向破坏全局趋势。
   - 提升多尺度特征融合的稳定性。

## 论文结果

论文在四个 IMTS 基准数据集上进行实验：

| Dataset | Variables | Instances | Observation Window | Prediction Window |
| --- | ---: | ---: | --- | --- |
| PhysioNet | 41 | 12,000 | 24 hours | 24 hours |
| MIMIC | 96 | 23,457 | 24 hours | 24 hours |
| Human Activity | 12 | 5,400 | 3000 ms | 1000 ms |
| USHCN | 5 | 26,736 | 24 months | 1 month |

与 18 个代表性 baseline 相比，SCORE 取得了更好的预测精度：

- 平均 MSE 相对降低 **8.59%**
- 平均 MAE 相对降低 **3.56%**
- 相比已有 ODE-based SOTA，训练单 epoch 加速 **13.2x**
- 推理加速 **2.12x**

消融实验表明，`CAP`、`M_var`、`M_ref` 和 ODE 连续隐动力学都是性能提升的重要来源。其中去掉 ODE 隐动力学会造成最大性能下降，说明连续轨迹几何是 SCORE 的核心结构先验。

## 项目结构

```text
fcs_code/
├── PatchTST/              # 主要实验代码与训练脚本
├── datasets/              # 数据集目录
└── readme.md              # 项目说明
```

## 运行方式

以下命令默认在 `PatchTST` 目录下执行：

```bash
cd PatchTST
```


### 结构掩码消融实验

```bash

# 当前推荐主实验
# ODE 曲率引导自适应分片 + 分组 M_var + M_ref
bash ./scripts/IMTS_physionet.sh 8

# 只启用 M_var
# 用变量硬隔离掩码限制早期 encoder 中不同变量之间的信息交叉污染
bash ./scripts/IMTS_physionet.sh 4

# 只启用 M_ref
# 用单向精细化掩码约束 refinement 只能从 coarse/低分辨率上下文取信息
bash ./scripts/IMTS_physionet.sh 5

```

## 变量分组

默认 `var_group_spec=""`，表示每个变量单独成组，即最强变量硬隔离。若需要让同类变量共享注意力，可以在 `PatchTST/scripts/IMTS_physionet.sh` 中修改：

```bash
var_group_spec="0,1,2|3,4|5,6"
```

含义是变量 `0,1,2` 为一组，`3,4` 为一组，`5,6` 为一组；`M_var` 只允许同组变量之间互相注意。

## 日志与指标

`IMTS_physionet.sh` 默认开启每轮训练进度条，并把简洁训练摘要保存到：

```text
PatchTST/logs/*.log
```

进度条只显示在终端，不再刷进日志文件。如需关闭，可以在 `PatchTST/scripts/IMTS_physionet.sh` 中修改：

```bash
progress_bar=0
save_log=0
```

测试阶段会输出两组指标：

- `std_mse/std_mae`: 标准化空间指标
- `raw_mse/raw_mae`: 反标准化后的原始尺度指标

## Citation

如果本工作对你的研究有帮助，请引用：

```bibtex
@article{score2026,
  title   = {SCORE: Single-pass Curvature-guided ODE Routing for Efficient Irregular Multivariate Time Series Forecasting},
  author  = {Firstname Lastname and Firstname Lastname},
  journal = {Frontiers of Computer Science},
  year    = {2026}
}
```

## Keywords

Irregular multivariate time series, Neural ODE, curvature-guided adaptive patching, structure-aware attention, variable routing, time series forecasting.
