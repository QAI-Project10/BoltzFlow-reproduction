# TODO.md --- Boltz-Flow 复现与 SO-101 仿真迁移

**执行方式：** 按顺序完成；`[ ]` 表示未完成，只有满足验收条件后才可改为
`[x]`。\
**执行前：** 必须先阅读同目录 `RULES.md`。

## 项目目标

先在 LIBERO 上复现 Boltz-Flow 的 CBM + SA 路径；再将条件能量模型的
source-selection 机制迁移到 SO-101 单臂 /
双臂仿真任务。当前不做真机实验，不做 Quantum TAMP / WBC。

## Phase 0 --- 环境与代码源检查

-   [x] 检查 Ubuntu 24.04、NVIDIA 驱动、CUDA、Python、RAM、磁盘和 GPU。
-   [x] 检查 RTX 5070 Ti 12GB 的 π0.5 batch-1
    推理是否可运行，记录峰值显存与延迟。
-   [x] 建立隔离的 OpenPI 与 LeRobot Python 环境。
-   [x] 克隆并固定 OpenPI、LeRobot、LIBERO 的 commit / 版本。
-   [x] 检查 π0.5 checkpoint 的访问权限、许可和实际输入输出接口。
-   [x] 输出 `docs/environment_report.md`。

**验收：** 环境可复现；版本和 commit 有记录；π0.5 推理成功或有明确
blocker。

## Phase 1 --- 未取得作者源码前，按论文独立复现

-   [x] 阅读论文第 2、3.1、3.2、3.3、4.1、4.3、4.6 节。
-   [x] 建立论文符号、公式、张量形状和代码模块对照表。
-   [ ] 复现 π0.5 + Gaussian source 的 LIBERO baseline。
-   [x] 实现 Conditional Boltzmann Machine（CBM）条件能量模型。
-   [x] 实现二进制 hidden state、QUBO / Ising 系数构造和 binary-spin
    转换。
-   [x] 实现 Gray-code 解码及 midpoint Gaussian quantile noise codec。
-   [x] 实现候选噪声生成、冻结 π0.5 的候选动作评估和 listwise energy
    loss。
-   [x] 实现经典 SA 求解器，并用小规模 brute force 验证。
-   [ ] 训练 CBM，第一轮保持 π0.5 完全冻结。
-   [ ] 评估 Gaussian baseline、随机候选选择、CBM + SA。
-   [ ] 记录论文数值与本地数值差异，输出
    `reports/reproduction_report.md`。

**验收：** 公式和编码单元测试通过；π0.5 参数未更新；SA
小规模验证通过；LIBERO 有完整 episode 结果；未将 SA 实验称为 CIM。

## Phase 2 --- 获取作者源码后进行差异核对

-   [ ] 获取官方仓库、commit、配置、训练脚本、评估脚本和 CIM 接口说明。
-   [ ] 逐模块对照独立实现与作者实现。
-   [ ] 核对 CBM 架构、能量符号、隐藏变量顺序、Gray Code、candidate
    pool、loss、SA 参数和评估协议。
-   [ ] 对相同输入 fixture 比较 energy、QUBO/Ising 系数、noise
    decode、candidate action、loss 和梯度。
-   [ ] 先运行官方 SA 路径。
-   [ ] 只有获得真实 CIM 访问权限后才运行 CIM 路径。
-   [ ] 输出 `docs/implementation_mapping.md` 和更新后的
    `reports/reproduction_report.md`。

**验收：** 差异可解释、关键模块有对照测试；CIM 结果只在真实使用 CIM
后报告。

## Phase 3 --- 从 LIBERO 迁移到 SO-101 单臂 / 双臂仿真

### 3.1 仿真环境与机器人模型

-   [x] 调查 LeRobot 当前版本对 SO-101
    模型、数据格式和仿真接口的支持情况。
-   [x] 确认 SO-101 单臂仿真模型、关节顺序、夹爪定义和控制接口。
-   [ ] 确认 SO-101
    双臂仿真模型是否存在；若不存在，评估可维护的模型组合方案并记录差异。
-   [x] 明确仿真器、版本、机器人模型来源、场景和控制频率。
-   [ ] 建立单臂与双臂统一的 observation/action schema 文档。

### 3.2 策略接口适配

-   [x] 核对 π0.5 / Flow Matching policy
    的输入观测、图像数量、状态维度、动作维度、归一化和 action horizon。
-   [x] 判断 LIBERO checkpoint 是否能直接用于
    SO-101；不得假定可直接迁移。
-   [x] 若不兼容，先建立 SO-101 对应的 flow-policy 接口或明确适配 /
    训练方案。
-   [ ] 确认 CBM 建模的 noise dimension、action horizon 和 policy flow
    source 完全匹配。
-   [ ] 单臂和双臂分别计算 hidden-bit
    数量：`N_h = H × d_e × B_q`，并记录每个参数的来源。
-   [ ] 不得把 LIBERO 的 `d_a=7`、`H=10`、`B_q=14` 直接复制到双臂配置。

### 3.3 仿真任务和数据

-   [ ] 先定义单臂 pick-and-place 仿真任务，建立可重复 reset 和 success
    判定。
-   [ ] 再定义双臂协作任务，例如双臂搬运、双臂共同定位 /
    放置；先确认任务确实需要双臂。
-   [ ] 记录观测、语言指令、关节状态、夹爪状态、动作、时间戳和 episode
    success。
-   [ ] 生成或收集适配仿真任务的 demonstrations；记录数据来源和
    train/validation/test 划分。
-   [ ] 确认数据归一化只使用训练集统计量。

### 3.4 迁移实验

-   [ ] 在同一 SO-101 仿真任务上建立 Gaussian source baseline。
-   [ ] 运行 CBM + SA source selection。
-   [ ] 对比随机候选选择与 CBM + SA。
-   [ ] 分别报告单臂和双臂结果，不合并成一个数字。
-   [ ] 记录成功率、任务完成时间、失败类型、policy latency、SA latency
    和显存。
-   [ ] 输出 `reports/so101_simulation_transfer_report.md`。

**验收：** 单臂仿真任务有可重复 baseline 和 CBM + SA
对照；双臂若模型与任务支持则完成对应实验，否则明确报告 blocker
和所需资源。所有结果标注为仿真结果，不称为真机结果或 LIBERO 榜单结果。

## Future --- 当前不执行，仅保留研究方向

### Future A：Quantum TAMP

-   [ ] 将优化变量从 Boltz-Flow 的初始噪声 bits 扩展到 task / skill /
    object / grasp / order / regrasp。
-   [ ] 定义 plan
    energy：任务完成、依赖关系、可达性、碰撞、运动代价和失败风险。
-   [ ] 比较 classical TAMP、传统组合优化、SA 与 CIM。
-   [ ] 研究其与 gate-based quantum circuit（例如
    QAOA）的关系；必须单独建模和验证，不得从 CIM 结果推导电路优势。

### Future B：Whole-Body / Long-Horizon Planning

-   [ ] 进一步扩展决策变量：task、base、contact、reference、whole-body
    mode / task priority。
-   [ ] 区分 TAMP、Reference Selection、Motion Planning 和 WBC/HQP。
-   [ ] 将动力学、摩擦、关节和扭矩安全限制保留在经典规划器 /
    控制器的硬约束中。
-   [ ] 研究 learned energy 是否能预测候选全身运动方案的执行质量。

## 每阶段必须交付

-   [x] `docs/environment_report.md`
-   [x] `docs/paper_notes.md`
-   [x] `docs/implementation_mapping.md`
-   [x] `reports/progress.md`
-   [x] `reports/reproduction_report.md`
-   [x] `reports/so101_simulation_transfer_report.md`
-   [x] `reports/acceptance_report.md`
-   [ ] 每个实验的 config、command、seed、commit、日志、checkpoint
    和原始 episode 数据
