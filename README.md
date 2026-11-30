# Boltz-Flow 复现

冻结 OpenPI π0.5，训练条件玻尔兹曼机（CBM）选择初始噪声。

| 已完成 | 待完成 | 实现边界 |
|---|---|---|
| Franka Panda · LIBERO Spatial / Object / Goal | LIBERO-10 / Long | 经典 SA；无真实 CIM、真机实验；非完整论文复现 |

## 成功率对比

**本地 CBM+SA 尚未复现上游收益；训练数据与配置未完全对齐。** 上游数值沿用已有记录。

| LIBERO | 本地 Gaussian | 本地 CBM+SA | 上游 Gaussian | 上游 SA / SA |
|---|---:|---:|---:|---:|
| Spatial | 492/500 · 98.4% | 484/500 · 96.8% | 96.4% | 99.4% |
| Object | 496/500 · 99.2% | 493/500 · 98.6% | 98.8% | 98.6% |
| Goal | 487/500 · 97.4% | 484/500 · 96.8% | 95.8% | 98.2% |
| Long | — | — | — | 96.2% |

| 对比条件 | 本地 | 上游 SA / SA |
|---|---|---|
| CBM 示教 | Spatial 30 条；验证 / 测试各 10 条 | 数量未披露 |
| CBM 训练步数 | 1,000 | 2,500 / 12,000：达到 97% / 98% SR 的收敛观测，非完整日程 |
| CBM 训练覆盖 | 仅 Spatial；同一模型评估 Object / Goal | 未确认与本地一致 |
| 训练 / 推理求解器 | SA / SA | SA / SA |
| 每任务评估 / 执行 horizon / Euler 步数 | 50 / 10 / 10 | 50 / 10 / 10 |

论文：[Boltz-Flow](https://arxiv.org/html/2611.31038)（v1，2026-11-23）。上表参照 SA / SA 消融；论文主方法为 CIM 训练、SA 推理。Long 未完成，不计算四套件均值。

## 方法与后续工作

```mermaid
flowchart LR
    O["观测 + 指令"] --> G["Gaussian 直接采样"]
    O --> B["CBM 条件能量"]
    B --> S["经典 SA 搜索"]
    S --> D["二进制解码 → 连续噪声"]
    G --> P["冻结 π0.5"]
    D --> P
    P --> L["Franka Panda / LIBERO<br/>Spatial · Object · Goal：已评估"]
    L -.-> A["对齐训练数据与配置"]
    A -.-> F["补齐 Long"]
```

| Gaussian | CBM | SA / CIM |
|---|---|---|
| 噪声来源 | 条件能量模型 | 低能量搜索求解器 |

SA 为经典算法。概念与指标详见 [速查表](docs/CONCEPTS_AND_METRICS.md)；最新评估结果以本页为准。

## 目录与版本管理

仅列出 [`.gitignore`](.gitignore) 未忽略、当前纳入 Git 的内容。

| 路径 | 内容 | 版本管理 |
|---|---|---|
| `boltzflow/` | CBM、能量目标、噪声编码、SA | 源码 |
| `scripts/` | 数据准备、训练、策略服务、评估、汇总、回放 | 脚本 |
| `tests/` | 核心算法、训练、评估续跑与汇总测试 | 测试 |
| `docs/CONCEPTS_AND_METRICS.md` | 概念与指标速查 | 文档 |
| `patches/` | OpenPI 运行时适配补丁 | 补丁 |
| `pyproject.toml` / `uv.lock` | Python 依赖声明 / 锁定版本 | 环境配置 |
| `README.md` / `.gitignore` | 项目概览 / 忽略规则 | 仓库配置 |

## 运行入口

Python ≥ 3.11 + uv；以下命令安装核心 / 训练依赖并运行测试。完整 LIBERO / OpenPI 实验另需配置对应环境。

```bash
uv sync --extra dev --extra train
uv run pytest
```

| 任务 | 脚本 |
|---|---|
| 准备示教子集 | `scripts/prepare_libero_subset.py` |
| 训练 CBM | `scripts/train_cbm_libero.py` |
| 策略服务 | `scripts/serve_boltzflow_policy.py` |
| LIBERO 评估 | `scripts/run_libero_eval.py` |
| 结果汇总 / 轨迹回放 | `scripts/summarize_libero_eval.py` / `scripts/replay_libero_trace.py` |
