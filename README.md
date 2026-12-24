# PDP / 缺失模态场景下的多模态情感分析与提示引导蒸馏

> 面向模态缺失的多模态情感分析（CMU-MOSI / CMU-MOSEI / CH-SIMS）：用可学习模态提示与提示引导的状态反演恢复缺失模态，再通过教师—学生蒸馏把不完整输入下的表征对齐到完整模态教师，实现缺失场景下的稳定情感预测。

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Focus](https://img.shields.io/badge/Focus-Incomplete%20Multimodal%20%C2%B7%20Distillation-blue)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**中文** | [English](#english)

真实多模态数据经常不完整：文本、音频、视觉中的任意一路或多路可能缺失。PDP 把这类问题统一为**部分状态不可见下的表征恢复与知识蒸馏**：先在完整模态上训练教师模型，再让学生模型在缺失输入下，借助可学习提示与反演生成器恢复缺失状态，并用样本级对比、相似度一致性与软目标三类蒸馏损失向教师对齐。工程重点是**缺失模式建模、提示引导的状态恢复、可审计的蒸馏目标与可复现的训练流程**。

---

## 一、问题定义与技术目标

多模态情感分析通常假设文本、音频、视觉三路齐备，但实际采集与传输中模态缺失普遍存在。直接丢弃缺失样本会浪费数据，简单补零或均值填充又会引入分布偏差。PDP 的目标是：**在任意缺失模式下，让学生模型的融合表征与预测尽量接近完整模态教师**。

| 技术问题 | 当前方案 | 当前状态 |
|---|---|---|
| 如何统一描述各种缺失情况？ | `missing_mode` 编码 6 种缺失模式与完整/随机模式，数据加载器按样本生成缺失掩码 | `data/load_data.py` 已实现 |
| 缺失模态的特征从哪里来？ | 可学习模态提示 `prompt_learner_T/A/V` + 反演 MLP `inversion_*`，由可见模态生成缺失模态特征 | `models/multiTask/MMPromptModel_03_learner.py` 已实现 |
| 恢复出的特征如何与教师对齐？ | 教师冻结、学生在线更新；SCD 拉近同样本表征、推开异样本表征；NCD/SaCo 对齐样本间相似度结构 | `trains/multiTask/MMPromptModel.py`、`distill/objectives.py` 已实现 |
| 如何兼顾预测精度与蒸馏约束？ | 多任务加权损失 + 3·NCD + 5·SCD，可选叠加软目标蒸馏 STDL | 训练流程已实现，权重可按数据集调整 |
| 如何评测缺失场景下的性能？ | 多随机种子统计 `Has0_acc_2`、`Has0_F1_score`、`MAE`、`Corr` 等指标 | 结果写入 `$PDP_RESULTS_ROOT/results/normals/` |
| 方法能否迁移到其他“部分状态不可见”场景？ | 把状态结构、校验与蒸馏损失抽象为与模型无关的组件，支持拒绝状态等部分可观测输入 | `distill/` 已实现，训练示例见 `examples/rejection_state_distillation.py` |
| 如何量化组件的正确性与开销？ | 多种子基准统计损失下降、接受率变化、参数更新量、校验检出率与单状态导出/校验耗时 | `scripts/benchmark_rejection_state.py` 已实现，报告写入 JSON |

代码基于 [Self-MM](https://github.com/thuiar/Self-MM) 的多模态训练框架改写。

---

## 二、方法框架

```text
教师链路（完整模态）
文本/音频/视觉 ──> 编码器（RoBERTa / Data2Vec-Audio / LSTM）──> 融合 ──> 情感预测
                                                        │
                                              教师权重（冻结，提供蒸馏目标）

学生链路（缺失模态，PDP 主模型）
可见模态 + 缺失掩码
   ├── prompt_learner_T/A/V（可学习提示，长度 4，维度 64）
   ├── inversion_* / generate_complete_data()（由可见模态反演缺失模态）
   ├── 跨模态注意力交互 ──> 融合 ──> 多任务情感预测
   └── 蒸馏损失：SCD（权重 5）+ NCD/SaCo（权重 3）+ 多任务加权损失

训练循环
教师前向（no_grad）──> 学生前向（带缺失模式）──> 计算损失 ──> 仅更新学生参数
```

---

## 三、方法设计

### 3.1 缺失模式定义

数据加载器与模型共用 `missing_mode` 编码：

| `missing_mode` | 可用模态 |
|---|---|
| `-1` | 随机缺失（每个样本以概率 `--incomplete_data_rate` 触发缺失） |
| `0` | 音频 + 视觉（缺文本） |
| `1` | 文本 + 视觉（缺音频） |
| `2` | 文本 + 音频（缺视觉） |
| `3` | 仅视觉（缺文本、音频） |
| `4` | 仅音频（缺文本、视觉） |
| `5` | 仅文本（缺音频、视觉） |
| `6` | 完整模态（文本 + 音频 + 视觉） |

### 3.2 提示引导的缺失状态反演

对每一种缺失模式，模型用对应的可学习提示与可见模态特征作为输入，通过 MLP 生成器恢复缺失模态的表征：

- 三组提示 `prompt_learner_T/A/V` 分别对应文本、音频、视觉，长度 4、维度 64；
- 9 个 `inversion_*` 生成器覆盖 6 种缺失模式下的不同恢复路径；
- `generate_complete_data()` 根据 `missing_mode` 选择生成器，把缺失位置补成可用于融合的特征；
- 恢复出的特征再进入跨模态注意力与融合头，而不是直接补零或均值填充。

这一设计的关键是：**提示提供“缺失状态应该长什么样”的先验，反演生成器负责把可见上下文映射到该先验附近**，从而让缺失输入下的融合表征仍接近完整模态教师的表征空间。

### 3.3 教师—学生蒸馏目标

教师模型在完整模态上训练并冻结，学生模型在缺失输入下训练。`distill/objectives.py` 提供三个与模型无关的损失：

**① 样本级对比蒸馏 SCD（Sample-level Contrastive Distillation）**

拉近同一样本的学生—教师融合表征，推开学生样本 $i$ 与教师样本 $j$：

$$\mathcal{L}_{\text{SCD}} = \frac{1}{N(N-1)}\left[\sum_i \| s_i - t_i \|_2^2 + \sum_{i \neq j} \max(0, \eta - \| s_i - t_j \|_2)^2\right]$$

其中 $\eta$ 为 margin（默认 0.5），同时约束局部对齐与全局区分度。

**② 相似度一致性蒸馏 NCD / SaCo（Similarity Consistency Distillation）**

对两组表征做 L2 归一化后计算样本间余弦相似度矩阵，最小化矩阵的 L1 差异：

$$\mathcal{L}_{\text{NCD}} = \frac{1}{N^2}\sum_{i,j}\left| \cos(s_i, s_j) - \cos(t_i, t_j) \right|$$

它保持样本间的相对几何结构，对学生容量小于教师的场景更宽容。

**③ 软目标蒸馏 STDL（Soft-Target Distillation Loss）**

$$\mathcal{L}_{\text{STDL}} = \alpha \, T^2 \, \mathrm{KL}\!\left(\mathrm{softmax}(z_t/T) \,\|\, \mathrm{softmax}(z_s/T)\right) + (1-\alpha)\,\mathrm{MSE}(z_s, y)$$

对齐温度平滑后的输出分布，可选加入硬标签监督。

**组合方式**：总损失 = 多任务加权损失 + $3 \cdot \mathcal{L}_{\text{NCD}}$ + $5 \cdot \mathcal{L}_{\text{SCD}}$（权重来自实验搜索，可按数据集重新调整）。多任务加权损失对单模态预测偏差大的样本赋予更高权重，促使学生修正弱模态。

### 3.4 训练流程

1. 用 `runBase.py` 在完整模态上训练教师模型，保存权重；
2. 用 `run_ts2.py` 加载教师权重并冻结，学生模型按 `missing_mode` 与 `incomplete_data_rate` 接收缺失输入；
3. 每个 batch：教师前向（`no_grad`）得到融合表征与单模态特征，学生前向得到对应表征；
4. 计算多任务损失、SCD 与 NCD，反向传播仅更新学生参数；
5. 按验证集指标保存最优学生权重，并输出多种子统计结果。

---

## 四、量化指标

### 4.1 缺失模态情感分析（实验口径）

指标为多随机种子均值；Acc-2 为二分类准确率，F1 为加权 F1，Acc-7 / Acc-5 为七 / 五分类准确率。缺失率实验覆盖 r = 0.0–0.7 共 8 档，Avg 为 8 档平均。

**模态级缺失下的关键对照（Acc-2 / F1，%）**

| 数据集 | 可用模态 | MS | DP | MPLMM | PDP |
|---|---|---|---|---|---|
| MOSI | 仅文本 (t) | 85.42 / 85.42 | 86.73 / 86.66 | 80.12 / 80.31 | **87.17 / 87.12** |
| MOSI | 音频+视觉 (a,v) | 57.14 / 57.13 | 58.68 / 58.44 | **65.02 / 65.41** | 60.26 / 60.51 |
| MOSI | 完整 (a,v,t) | 85.86 / 85.79 | 86.44 / 86.29 | 83.10 / 83.20 | **87.03 / 86.95** |
| MOSEI | 仅文本 (t) | 83.71 / 83.54 | 83.87 / 83.02 | 84.04 / 84.27 | **84.89 / 84.74** |
| MOSEI | 完整 (a,v,t) | 83.71 / 83.54 | 83.67 / 83.70 | 82.64 / 82.62 | **84.10 / 84.04** |
| SIMS | 仅文本 (t) | 78.56 / 77.33 | 78.34 / 78.66 | 79.75 / 78.74 | **80.53 / 80.29** |
| SIMS | 音频+视觉 (a,v) | 72.21 / 72.58 | 73.74 / 74.26 | 65.28 / 74.02 | **76.81 / 77.06** |

**不同缺失率下的平均性能（r = 0.0–0.7，8 档平均，Acc-2 / F1 / Acc-7 或 Acc-5，%）**

| 数据集 | MPLMM | DP | PDP |
|---|---|---|---|
| MOSI | 78.8 / 79.1 / 41.7 | 79.2 / 79.1 / 40.0 | **80.9 / 80.8 / 42.7** |
| MOSEI | 79.8 / 78.7 / 46.7 | 80.2 / 79.7 / 43.7 | **80.8 / 80.3 / 48.5** |
| SIMS | 77.0 / 77.0 / 42.2 | 76.9 / 77.0 / 45.1 | **78.4 / 78.4 / 46.2** |

鲁棒性：在 SIMS 上，缺失率从 0.0 升到 0.7 时，Acc-2 下降幅度 TETFN 为 10.9 个百分点、MPLMM 为 5.5 个百分点，PDP 仅 4.6 个百分点。

**消融（模态级缺失，Acc-2，%）**

| 数据集 | 模式 | PDP | w/o SCD | w/o NCD | w/o G_P (DP) | w/o MCIM |
|---|---|---|---|---|---|---|
| MOSI | (t) | **87.17** | 83.82 | 83.24 | 86.73 | 83.24 |
| MOSI | (a,v) | **60.20** | 57.00 | 55.83 | 58.75 | 58.02 |
| MOSEI | (t) | **84.89** | 81.46 | 80.77 | 83.88 | 83.07 |
| MOSEI | (a,v) | **63.02** | 60.72 | 59.99 | 61.02 | 59.61 |
| SIMS | (t) | **80.53** | 77.68 | 78.99 | 78.34 | 77.68 |
| SIMS | (a,v) | **76.81** | 73.74 | 73.74 | 73.74 | 74.62 |

去掉 SCD 或 NCD 都会带来明显下降，说明两类蒸馏约束互补：SCD 负责逐样本对齐，NCD 负责保持样本间结构；去掉提示引导生成（退化为 DP）在弱模态场景下降尤为显著。

### 4.2 蒸馏组件基准（合成张量口径）

> **指标口径必读**：以下数字由 `scripts/benchmark_rejection_state.py` 在 CPU、PyTorch 2.16、玩具语言模型（vocab 64、hidden 32、提议长度 K=6、batch 8、60 步、5 个随机种子）上测得，用于验证“状态提取 → 校验 → 蒸馏 → 参数更新”数据通路的正确性与开销，**不代表真实语言模型的接受率或推理加速效果**。

| 指标 | 数值（5 种子均值） |
|---|---|
| 蒸馏损失（首步 → 末步） | 0.1078 → 0.0156 |
| 损失下降幅度 | 85.5% |
| 接受率（首轮 → 末轮） | 0.062 → 0.258 |
| 草稿参数更新 L2 范数 | 7.770 |
| 校验器对损坏样本的检出率 | 6 / 6（100%） |
| 单状态导出耗时 | 0.189 ms |
| 单状态加载 + 校验耗时 | 0.359 ms |
| 单状态导出 + 校验总开销 | 0.549 ms |

各种子明细：

| seed | 损失（首 → 末） | 下降 | 接受率（首 → 末） | 参数更新范数 |
|---|---|---|---|---|
| 0 | 0.1062 → 0.0154 | 85.5% | 0.062 → 0.354 | 7.59 |
| 1 | 0.1135 → 0.0125 | 89.0% | 0.104 → 0.333 | 7.86 |
| 2 | 0.0996 → 0.0179 | 82.1% | 0.125 → 0.167 | 8.09 |
| 3 | 0.1096 → 0.0181 | 83.5% | 0.000 → 0.208 | 8.24 |
| 4 | 0.1102 → 0.0139 | 87.4% | 0.021 → 0.229 | 7.07 |

复现命令：

```bash
python scripts/benchmark_rejection_state.py --seeds 5 --steps 60
```

报告写入 `$PDP_RESULTS_ROOT/rejection_state/benchmark.json`，包含配置、各种子结果、聚合指标、校验鲁棒性与导出开销。

---

## 五、蒸馏框架的迁移：部分可观测状态

PDP 的核心并不依赖“模态”这一具体形式，而是处理**部分状态不可见**的通用问题：缺失模态、被拒绝的 token、被遮挡的观测都可以看作同一类输入。为此仓库把方法拆成可复用组件：

| 组件 | 作用 | 位置 |
|---|---|---|
| `RejectionState` | 统一保存部分可观测样本的 id、位置、可见/不可见标记、教师隐藏状态与 logits | `distill/rejection_state.py` |
| `validate()` / 检查脚本 | 校验 id、位置、标记与隐藏状态的对应关系，输出 JSON 报告 | `distill/rejection_state.py`、`scripts/check_rejection_state.py` |
| SCD / NCD / STDL | 与模型无关的蒸馏损失，可按不可见掩码取子集 | `distill/objectives.py` |
| 训练示例 | 在合成张量上跑通“产生部分可观测状态 → 校验 → 计算损失 → 更新学生参数”的循环 | `examples/rejection_state_distillation.py` |

以投机解码为例：目标模型验证草稿 token 时，被拒绝位置的隐藏状态已经算出，可视为“教师提供的部分可观测状态”；草稿模型对应学生，按拒绝掩码计算 SCD/NCD/STDL 并在线更新。`examples/rejection_state_distillation.py` 用小型玩具模型模拟这一过程，`propose_and_verify` 是唯一需要替换为真实推理引擎接口的函数。

迁移到该场景时，评测指标与基准脚本一一对应：

| 指标 | 定义 | 测量位置 |
|---|---|---|
| 接受率 | 被接受 token 数 / 提议 token 数 | 训练循环每轮统计 |
| 拒绝 token 占比 | 被拒绝 token 数 / 提议 token 数 | `rejected_mask` 统计 |
| 蒸馏损失下降 | (首步损失 − 末步损失) / 首步损失 | 训练循环首末步 |
| 参数更新量 | 学生参数更新前后的 L2 范数 | 训练循环结束时 |
| 状态导出 / 校验开销 | 单状态 save、load+validate 的平均毫秒数 | `export_overhead()` |
| 校验检出率 | 损坏样本被 `validate()` 拒绝的比例 | `validator_robustness()` |

接入真实推理引擎后，还需在固定模型上补充端到端接受率、解码延迟与开启状态导出后的额外开销对比。

---

## 六、目录结构

```
PDP/
├── models/
│   ├── multiTask/               # PDP 主模型、教师模型、消融与基线
│   │   └── MMPromptModel_03_learner.py   # 提示 + 反演 + 融合主模型
│   ├── subNets/                 # 编码器与 Transformer 模块
│   └── AMIO*.py                 # 模型包装器（教师 / 学生 / 基线 / 消融）
├── trains/
│   ├── ATIO.py                  # 训练入口分发
│   └── multiTask/               # 训练循环（含 SCD、NCD、多任务损失）
├── distill/                     # 与模型无关的蒸馏组件
│   ├── rejection_state.py       # 部分可观测状态结构、校验、序列化、组 batch
│   └── objectives.py            # SCD / NCD(SaCo) / STDL 蒸馏损失
├── examples/
│   └── rejection_state_distillation.py  # 合成数据上的蒸馏训练循环
├── scripts/
│   ├── check_rejection_state.py # 状态文件校验脚本
│   ├── benchmark_rejection_state.py  # 蒸馏组件基准（损失/接受率/开销/校验鲁棒性）
│   └── run_mosei_*.sh           # MOSEI 批量实验脚本
├── config/
│   ├── paths.py                 # 统一路径配置（环境变量可覆盖）
│   ├── config_regression.py     # 模型与数据集超参数
│   └── config_tune.py           # 随机搜索超参范围
├── data/load_data.py            # 数据加载与缺失模式构造
├── runBase*.py                  # 训练教师模型
├── run_ts2*.py                  # 训练 PDP 学生模型
├── run_dp.py, run_ms.py         # 对照基线
├── run_mosei_ablation.py        # 消融实验入口
├── run_mosei_prompt_length.py   # 提示长度实验入口
├── environment.yml              # 完整 conda 环境
└── requirements.txt             # 核心依赖
```

---

## 七、运行方式

### 7.1 环境

Python 3.9+、PyTorch 2.x、Transformers 4.43（精确版本见 `environment.yml`），建议使用 CUDA GPU。

```bash
pip install -r requirements.txt
# 或
conda env create -f environment.yml && conda activate AA-MM
```

### 7.2 数据与路径配置

路径通过 `config/paths.py` 的环境变量配置：`PDP_DATA_ROOT`、`PDP_PRETRAINED_ROOT`、`PDP_RESULTS_ROOT`（默认均为仓库下的 `datasets/`、`pretrained_models/`、`results/`）。期望目录结构：

```
$PDP_DATA_ROOT/
├── MOSI/Processed/{aligned_50.pkl, unaligned_50.pkl}
├── MOSEI/Processed/unaligned_50.pkl
└── SIMS/Processed/unaligned_39.pkl

$PDP_PRETRAINED_ROOT/
├── roberta-large/               # MOSI / MOSEI 文本编码器
├── data2vec-audio-base/         # MOSI / MOSEI 音频编码器
├── chinese-roberta-wwm-ext/     # SIMS 文本编码器
└── chinese-hubert-base/         # SIMS 音频编码器
```

### 7.3 训练教师模型（完整模态）

```bash
python runBase.py --datasetName mosei --gpu_ids 0
```

MOSI 有 `runBase-aV.py`（带视觉编码器）与 `runBase-nV.py`（不带视觉编码器）两个变体；SIMS 使用 `runBase.py --datasetName sims`。

### 7.4 训练 PDP 学生模型（缺失模态）

```bash
python run_ts2.py --datasetName mosei \
  --teacherModel_save_path results/modelsBase/mm_base-mosei-regression-me.pth \
  --incomplete_data_rate 0.7 --missing_mode -1 --gpu_ids 0
```

- `run_ts2.py`：MOSEI；`run_ts2-aV.py` / `run_ts2-nV.py`：MOSI 变体；`run_ts2_sims_aV.py`：SIMS
- `--missing_mode {0..6}` 固定缺失模式；`--full_data True` 在完整数据上评测
- 结果写入 `$PDP_RESULTS_ROOT/results/normals/<dataset>-<train_mode>.csv`，日志写入 `<repo>/logs/`

### 7.5 消融与基线

```bash
python run_mosei_ablation.py --ablation_type no_scd --teacherModel_save_path <teacher.pth>
python run_mosei_prompt_length.py --prompt_length_override 8 --teacherModel_save_path <teacher.pth>
python run_dp.py --teacherModel_save_path <teacher.pth>
python run_ms.py --teacherModel_save_path <teacher.pth>
```

批量脚本位于 `scripts/`，可用 `PYTHON_BIN`、`GPU_ID`、`TEACHER_CKPT`、`PDP_RESULTS_ROOT` 覆盖默认配置。

### 7.6 蒸馏组件训练示例、基准与状态校验（可选）

```bash
# 合成张量上的蒸馏训练循环：产生部分可观测状态 → 校验 → 计算损失 → 更新学生参数
python examples/rejection_state_distillation.py --steps 60

# 校验导出的状态文件
python scripts/check_rejection_state.py results/rejection_state/state_last.pt

# 蒸馏组件基准：多种子损失/接受率、校验鲁棒性、导出开销
python scripts/benchmark_rejection_state.py --seeds 5 --steps 60
```

训练循环每轮打印接受率、不可见 token 数与损失，并保存一份状态样本；检查脚本输出 JSON 校验报告（token 数、可见/不可见数、接受率、隐藏维度、位置与标记对应关系），文件不合法时以非零状态退出。

---

## 八、当前状态与后续工作

- [x] 缺失模式建模与数据加载（`data/load_data.py`）
- [x] 提示引导的缺失状态反演与融合主模型（`models/multiTask/MMPromptModel_03_learner.py`）
- [x] 教师—学生蒸馏训练流程（`trains/multiTask/MMPromptModel.py`）
- [x] 与模型无关的状态结构、校验与蒸馏损失（`distill/`）
- [x] 合成数据上的蒸馏训练循环、状态校验脚本与可复现基准（`scripts/benchmark_rejection_state.py`）
- [ ] 将状态提取接口接入真实推理引擎，导出真实模型的部分可观测状态
- [ ] 在固定模型上测量接受率、延迟与状态导出的额外开销，形成实验报告

---

## 九、说明与许可

- 本代码基于 [Self-MM](https://github.com/thuiar/Self-MM)（AAAI 2021）的多模态训练框架改写，沿用其 MIT 许可证，见 `LICENSE`。

---

<a id="english"></a>
## English

**PDP / Multimodal Sentiment Analysis with Missing Modalities via Prompt-Guided Distillation**

> Multimodal sentiment analysis under missing modalities (CMU-MOSI / CMU-MOSEI / CH-SIMS): recover missing modalities with learnable modality prompts and prompt-guided state inversion, then align the student's representations to a complete-modality teacher via distillation for stable predictions under incomplete inputs.

Real multimodal data is often incomplete: any of text, audio or vision may be missing. PDP treats this as **representation recovery and knowledge distillation under partially invisible states**: train a teacher on complete modalities, then let the student recover missing states from visible inputs with learnable prompts and inversion generators, and align to the teacher with sample-level contrastive, similarity-consistency and soft-target distillation losses. The engineering focus is **missing-mode modeling, prompt-guided state recovery, auditable distillation objectives and a reproducible training pipeline**.

### 1. Problem statement and technical goals

Multimodal sentiment analysis usually assumes all three modalities are present, but missing modalities are common in real collection and transmission. Dropping incomplete samples wastes data; zero/mean padding introduces distribution bias. PDP's goal: **under any missing mode, make the student's fused representation and prediction as close as possible to the complete-modality teacher**.

| Technical problem | Current approach | Status |
|---|---|---|
| Describe all missing patterns uniformly | `missing_mode` encodes 6 missing patterns plus complete/random modes; loader builds per-sample masks | implemented in `data/load_data.py` |
| Where do missing-modality features come from? | learnable prompts `prompt_learner_T/A/V` + inversion MLPs `inversion_*` generate missing features from visible ones | implemented in `models/multiTask/MMPromptModel_03_learner.py` |
| Align recovered features with the teacher | frozen teacher, online-updated student; SCD pulls same-sample representations and pushes different ones; NCD/SaCo aligns inter-sample similarity structure | implemented in `trains/multiTask/MMPromptModel.py`, `distill/objectives.py` |
| Balance prediction accuracy and distillation | multi-task weighted loss + 3·NCD + 5·SCD, optional STDL | implemented; weights tunable per dataset |
| Evaluate under missingness | multi-seed statistics of `Has0_acc_2`, `Has0_F1_score`, `MAE`, `Corr` | results written to `$PDP_RESULTS_ROOT/results/normals/` |
| Transfer to other partially-observable settings | model-agnostic state structure, validation and losses; supports rejection states and other partial inputs | implemented in `distill/`; training example in `examples/rejection_state_distillation.py` |
| Quantify component correctness and overhead | multi-seed benchmark of loss reduction, acceptance-rate change, parameter update norm, validator detection rate and per-state export/validate time | implemented in `scripts/benchmark_rejection_state.py`; JSON report |

The code is built on the [Self-MM](https://github.com/thuiar/Self-MM) multimodal training framework.

### 2. Method framework

```text
Teacher path (complete modalities)
text/audio/vision ──> encoders (RoBERTa / Data2Vec-Audio / LSTM) ──> fusion ──> sentiment prediction
                                                        │
                                              teacher weights (frozen, distillation targets)

Student path (missing modalities, main PDP model)
visible modalities + missing mask
   ├── prompt_learner_T/A/V (learnable prompts, length 4, dim 64)
   ├── inversion_* / generate_complete_data() (invert missing modalities from visible ones)
   ├── cross-modal attention ──> fusion ──> multi-task sentiment prediction
   └── distillation: SCD (weight 5) + NCD/SaCo (weight 3) + multi-task weighted loss

Training loop
teacher forward (no_grad) ──> student forward (with missing mode) ──> losses ──> update student only
```

### 3. Method design

#### 3.1 Missing modes

| `missing_mode` | Available modalities |
|---|---|
| `-1` | random missingness (per-sample probability `--incomplete_data_rate`) |
| `0` | Audio + Vision (Text missing) |
| `1` | Text + Vision (Audio missing) |
| `2` | Text + Audio (Vision missing) |
| `3` | Vision only |
| `4` | Audio only |
| `5` | Text only |
| `6` | Full (Text + Audio + Vision) |

#### 3.2 Prompt-guided missing-state inversion

For each missing mode, the model feeds the corresponding learnable prompt and visible-modality features into MLP generators to recover the missing representation: three prompt groups `prompt_learner_T/A/V` (length 4, dim 64), nine `inversion_*` generators covering the recovery paths of the six missing modes, and `generate_complete_data()` selecting generators by `missing_mode`. Recovered features then enter cross-modal attention and fusion instead of zero/mean padding. The prompts provide a prior of "what the missing state should look like", and the inversion generators map visible context towards that prior.

#### 3.3 Teacher-student distillation objectives

1. **SCD (sample-level contrastive distillation)**: $\mathcal{L}_{\text{SCD}} = \frac{1}{N(N-1)}[\sum_i \|s_i - t_i\|_2^2 + \sum_{i\neq j}\max(0, \eta - \|s_i - t_j\|_2)^2]$, margin $\eta=0.5$.
2. **NCD / SaCo (similarity consistency distillation)**: $\mathcal{L}_{\text{NCD}} = \frac{1}{N^2}\sum_{i,j}|\cos(s_i,s_j) - \cos(t_i,t_j)|$, preserving relative geometry.
3. **STDL (soft-target distillation)**: temperature-scaled KL between student and teacher logits, optionally plus hard-label MSE.

Combined loss: multi-task weighted loss + $3\mathcal{L}_{\text{NCD}}$ + $5\mathcal{L}_{\text{SCD}}$ (weights from experiments; retune per dataset). The multi-task weighted loss upweights samples whose unimodal predictions deviate most, pushing the student to fix weak modalities.

#### 3.4 Training pipeline

1. Train the teacher on complete modalities with `runBase.py` and save weights.
2. Load and freeze the teacher in `run_ts2.py`; the student receives incomplete inputs according to `missing_mode` and `incomplete_data_rate`.
3. Per batch: teacher forward (`no_grad`) yields fused and unimodal representations; student forward yields its counterparts.
4. Compute multi-task loss, SCD and NCD; backpropagate only into the student.
5. Save the best student by validation metric and emit multi-seed statistics.

### 4. Quantitative metrics

#### 4.1 Missing-modality sentiment analysis (experimental protocol)

Metrics are multi-seed means; Acc-2 is binary accuracy, F1 is weighted F1, Acc-7 / Acc-5 are 7/5-class accuracy. Missing-rate experiments cover r = 0.0–0.7 (8 levels); Avg is the mean over the 8 levels.

**Key comparisons under modality-level missingness (Acc-2 / F1, %)**

| Dataset | Available | MS | DP | MPLMM | PDP |
|---|---|---|---|---|---|
| MOSI | text only (t) | 85.42 / 85.42 | 86.73 / 86.66 | 80.12 / 80.31 | **87.17 / 87.12** |
| MOSI | audio+vision (a,v) | 57.14 / 57.13 | 58.68 / 58.44 | **65.02 / 65.41** | 60.26 / 60.51 |
| MOSI | full (a,v,t) | 85.86 / 85.79 | 86.44 / 86.29 | 83.10 / 83.20 | **87.03 / 86.95** |
| MOSEI | text only (t) | 83.71 / 83.54 | 83.87 / 83.02 | 84.04 / 84.27 | **84.89 / 84.74** |
| MOSEI | full (a,v,t) | 83.71 / 83.54 | 83.67 / 83.70 | 82.64 / 82.62 | **84.10 / 84.04** |
| SIMS | text only (t) | 78.56 / 77.33 | 78.34 / 78.66 | 79.75 / 78.74 | **80.53 / 80.29** |
| SIMS | audio+vision (a,v) | 72.21 / 72.58 | 73.74 / 74.26 | 65.28 / 74.02 | **76.81 / 77.06** |

**Average performance across missing rates (r = 0.0–0.7, mean of 8 levels, Acc-2 / F1 / Acc-7 or Acc-5, %)**

| Dataset | MPLMM | DP | PDP |
|---|---|---|---|
| MOSI | 78.8 / 79.1 / 41.7 | 79.2 / 79.1 / 40.0 | **80.9 / 80.8 / 42.7** |
| MOSEI | 79.8 / 78.7 / 46.7 | 80.2 / 79.7 / 43.7 | **80.8 / 80.3 / 48.5** |
| SIMS | 77.0 / 77.0 / 42.2 | 76.9 / 77.0 / 45.1 | **78.4 / 78.4 / 46.2** |

Robustness: on SIMS, raising the missing rate from 0.0 to 0.7 drops Acc-2 by 10.9 points for TETFN and 5.5 points for MPLMM, but only 4.6 points for PDP.

**Ablation (modality-level missingness, Acc-2, %)**

| Dataset | Mode | PDP | w/o SCD | w/o NCD | w/o G_P (DP) | w/o MCIM |
|---|---|---|---|---|---|---|
| MOSI | (t) | **87.17** | 83.82 | 83.24 | 86.73 | 83.24 |
| MOSI | (a,v) | **60.20** | 57.00 | 55.83 | 58.75 | 58.02 |
| MOSEI | (t) | **84.89** | 81.46 | 80.77 | 83.88 | 83.07 |
| MOSEI | (a,v) | **63.02** | 60.72 | 59.99 | 61.02 | 59.61 |
| SIMS | (t) | **80.53** | 77.68 | 78.99 | 78.34 | 77.68 |
| SIMS | (a,v) | **76.81** | 73.74 | 73.74 | 73.74 | 74.62 |

Removing SCD or NCD causes clear drops, showing the two constraints are complementary: SCD aligns per-sample representations, NCD preserves inter-sample structure. Removing prompt-guided generation (degenerating to DP) hurts most in weak-modality settings.

#### 4.2 Distillation-component benchmark (synthetic-tensor protocol)

> **Read the protocol first**: these numbers come from `scripts/benchmark_rejection_state.py` on CPU, PyTorch 2.16, with toy language models (vocab 64, hidden 32, proposal length K=6, batch 8, 60 steps, 5 seeds). They verify the correctness and overhead of the "state extraction → validation → distillation → parameter update" data path; they **do not represent acceptance rates or inference speedups of real language models**.

| Metric | Value (mean over 5 seeds) |
|---|---|
| Distillation loss (first → last step) | 0.1078 → 0.0156 |
| Loss reduction | 85.5% |
| Acceptance rate (first → last round) | 0.062 → 0.258 |
| Draft parameter update L2 norm | 7.770 |
| Validator detection rate on corrupted states | 6 / 6 (100%) |
| Per-state export time | 0.189 ms |
| Per-state load + validate time | 0.359 ms |
| Per-state export + validate overhead | 0.549 ms |

Per-seed details:

| seed | loss (first → last) | reduction | acceptance (first → last) | param update norm |
|---|---|---|---|---|
| 0 | 0.1062 → 0.0154 | 85.5% | 0.062 → 0.354 | 7.59 |
| 1 | 0.1135 → 0.0125 | 89.0% | 0.104 → 0.333 | 7.86 |
| 2 | 0.0996 → 0.0179 | 82.1% | 0.125 → 0.167 | 8.09 |
| 3 | 0.1096 → 0.0181 | 83.5% | 0.000 → 0.208 | 8.24 |
| 4 | 0.1102 → 0.0139 | 87.4% | 0.021 → 0.229 | 7.07 |

Reproduce:

```bash
python scripts/benchmark_rejection_state.py --seeds 5 --steps 60
```

The report is written to `$PDP_RESULTS_ROOT/rejection_state/benchmark.json` with configuration, per-seed results, aggregates, validator robustness and export overhead.

### 5. Transferring the distillation framework to partially-observable states

PDP's core does not depend on "modality" specifically; it handles **partially invisible states** in general: missing modalities, rejected tokens and occluded observations are the same kind of input. The repository therefore exposes reusable components:

| Component | Role | Location |
|---|---|---|
| `RejectionState` | stores ids, positions, visible/invisible flags, teacher hidden states and logits of a partially-observable sample | `distill/rejection_state.py` |
| `validate()` / checker | verifies id/position/flag/hidden-state correspondence, emits a JSON report | `distill/rejection_state.py`, `scripts/check_rejection_state.py` |
| SCD / NCD / STDL | model-agnostic losses, restrictable by an invisible mask | `distill/objectives.py` |
| Training example | synthetic-tensor loop: produce partial states → validate → compute losses → update student | `examples/rejection_state_distillation.py` |

In speculative decoding, for instance, the target's hidden states at rejected positions are already computed during verification and can be treated as teacher-provided partially-observable states; the draft model is the student, updated online with SCD/NCD/STDL on the rejection mask. `examples/rejection_state_distillation.py` simulates this with toy models, and `propose_and_verify` is the single function to replace with a real inference-engine interface.

Evaluation metrics for this setting map one-to-one to the benchmark script:

| Metric | Definition | Measured in |
|---|---|---|
| Acceptance rate | accepted tokens / proposed tokens | per-round loop statistics |
| Rejected-token ratio | rejected tokens / proposed tokens | `rejected_mask` statistics |
| Loss reduction | (first-step loss − last-step loss) / first-step loss | first/last loop steps |
| Parameter update magnitude | L2 norm of student parameter change | end of loop |
| Export / validation overhead | mean ms per state for save and load+validate | `export_overhead()` |
| Validator detection rate | fraction of corrupted states rejected by `validate()` | `validator_robustness()` |

After wiring a real inference engine, end-to-end acceptance rate, decoding latency and the extra overhead of enabling state export should additionally be measured on fixed models.

### 6. Repository layout

```
PDP/
├── models/                      # PDP main model, teacher, ablations, baselines, encoders
├── trains/                      # training loops with SCD, NCD and multi-task losses
├── distill/                     # model-agnostic state structure, validation, losses
├── examples/rejection_state_distillation.py
├── scripts/                     # check_rejection_state.py, benchmark_rejection_state.py + MOSEI batch scripts
├── config/                      # paths.py, config_regression.py, config_tune.py
├── data/load_data.py            # loader and missing-mode construction
├── runBase*.py, run_ts2*.py     # teacher / student entry points
├── run_dp.py, run_ms.py, run_mosei_*.py
├── environment.yml, requirements.txt
└── LICENSE
```

### 7. Running

```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml

# teacher (complete modalities)
python runBase.py --datasetName mosei --gpu_ids 0

# PDP student (random missingness, rate 0.7)
python run_ts2.py --datasetName mosei \
  --teacherModel_save_path results/modelsBase/mm_base-mosei-regression-me.pth \
  --incomplete_data_rate 0.7 --missing_mode -1 --gpu_ids 0
```

Paths are configured via `config/paths.py` environment variables `PDP_DATA_ROOT`, `PDP_PRETRAINED_ROOT`, `PDP_RESULTS_ROOT` (defaulting to `datasets/`, `pretrained_models/`, `results/` under the repo). Expected layout: `MOSI/Processed/{aligned_50.pkl, unaligned_50.pkl}`, `MOSEI/Processed/unaligned_50.pkl`, `SIMS/Processed/unaligned_39.pkl`; pretrained folders `roberta-large`, `data2vec-audio-base`, `chinese-roberta-wwm-ext`, `chinese-hubert-base`.

Ablations and baselines: `run_mosei_ablation.py` (`no_scd` / `no_ncd` / `no_mcim`), `run_mosei_prompt_length.py`, `run_dp.py`, `run_ms.py`; batch scripts in `scripts/` accept `PYTHON_BIN`, `GPU_ID`, `TEACHER_CKPT`, `PDP_RESULTS_ROOT`.

Optional distillation-component example and state validation:

```bash
python examples/rejection_state_distillation.py --steps 60
python scripts/check_rejection_state.py results/rejection_state/state_last.pt
python scripts/benchmark_rejection_state.py --seeds 5 --steps 60
```

The loop prints acceptance rate, invisible-token count and loss per iteration and saves one state sample; the checker emits a JSON report and exits non-zero on malformed input.

### 8. Status and roadmap

- [x] Missing-mode modeling and data loading
- [x] Prompt-guided missing-state inversion and fusion model
- [x] Teacher-student distillation training pipeline
- [x] Model-agnostic state structure, validation and losses
- [x] Synthetic-tensor distillation loop, state checker and reproducible benchmark (`scripts/benchmark_rejection_state.py`)
- [ ] Wire state extraction into a real inference engine
- [ ] Acceptance-rate / latency / export-overhead measurements and experiment report

### 9. Notes and license

- Built on the [Self-MM](https://github.com/thuiar/Self-MM) (AAAI 2021) multimodal training framework; MIT license retained, see `LICENSE`.
