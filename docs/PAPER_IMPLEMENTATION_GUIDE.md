# PAPER_IMPLEMENTATION_GUIDE.md --- 论文机制与实现参考

**主论文：** Jiang et al., *Boltz-Flow: Generating High-Quality Robot
Action from Boltzmann Machine*\
**arXiv：** https://arxiv.org/abs/2611.31038\
**HTML：** https://arxiv.org/html/2611.31038\
**PDF：** https://arxiv.org/pdf/2611.31038

本文件供 Codex
在实现时查阅。若论文主文没有给出某个实现细节，必须标记"论文未明确说明"，并从
supplementary material 或作者代码确认，不得自行声称是论文参数。

## 1. 论文各部分要解决什么问题

  -----------------------------------------------------------------------------------------
  论文位置                内容                             实现任务
  ----------------------- -------------------------------- --------------------------------
  Sec. 1                  动机：固定 Gaussian source       理解 source selection 的研究问题
                          不能针对当前条件选择合适的噪声   

  Sec. 2                  Energy-based model 与 Ising /    区分 CBM、CIM 和 QBM
                          CIM 背景                         

  Sec. 3.1                冻结 Flow Matching               保持 policy frozen
                          Policy，替换其初始噪声来源       

  Sec. 3.2 Eq. (3)--(4)   Conditional Boltzmann Machine    实现条件能量

  Sec. 3.2 Eq. (5)        Ising-based sampling             实现 QUBO / Ising 映射

  Sec. 3.2 Eq. (6)        Binary state 到连续 Gaussian     实现 Gray-code codec
                          noise                            

  Sec. 3.2                CPU--GPU--CIM execution          明确各模块运行位置

  Sec. 3.3 Eq. (8)--(9)   Candidate quality 与 listwise    实现训练目标
                          energy learning                  

  Sec. 4.1                LIBERO / LIBERO-Plus / RoboTwin  对齐 benchmark
                          实验协议                         

  Sec. 4.3                source 与 solver ablation        复现 SA / CIM 对照

  Sec. 4.6                真实世界实验                     仅作论文背景；当前项目不做真机
  -----------------------------------------------------------------------------------------

## 2. Boltz-Flow 的主流程

``` text
Observation + Language
          |
          v
Condition Encoder
          |
          v
Condition z
          |
          v
Conditional Boltzmann Machine
          |
          v
Binary hidden states h
          |
          v
QUBO / Ising energy
          |
          v
SA or CIM search
          |
          v
Selected low-energy binary state
          |
          v
Gray-code decoding
          |
          v
Continuous Gaussian initial noise
          |
          v
Frozen Flow Matching Policy
          |
          v
Robot action sequence
```

核心变化不是替换整个 VLA / Flow Matching policy，而是学习一个条件化的
source distribution，选择更适合当前 observation 和 instruction
的初始噪声。

## 3. CBM 能量模型

论文将完整变量写为：

\[ x=\[z;h\], `\qquad `{=tex}h`\in`{=tex}{0,1}\^{N_h} \]

其中 `z` 是条件表示，`h` 是二进制隐藏变量。论文给出的二次能量形式为：

\[ E\_`\psi`{=tex}(z,h)=-x^`\mathsf{T}`{=tex}b-x^`\mathsf{T}`{=tex}Qx \]

-   `b`：偏置参数。
-   `Q`：二次耦合矩阵。
-   `z`：由条件编码器产生的可见条件变量。
-   `h`：被 Ising 求解器搜索的二进制变量。
-   `psi`：能量模型相关的可学习参数。

对于固定 `z`，将与 `h` 无关的常数项移除，可得到二进制二次优化形式：

\[ E_z(h)=C(z)+`\sum`{=tex}*i
a_i(z)h_i+`\sum`{=tex}*{i\<j}J\_{ij}(z)h_ih_j \]

再使用：

\[ s_i=2h_i-1,`\qquad `{=tex}s_i`\in`{=tex}{-1,+1} \]

转换成 Ising 自旋变量。代码必须验证 bit-space 与 spin-space
的能量排序一致；常数偏移不影响最优解。

**实现提醒：** 论文能量表达式中的矩阵是否对称、对角项如何处理、QUBO
系数如何从完整矩阵抽取，必须按论文公式和作者代码核实。不要因为常见实现习惯而自行更改系数
2 或符号。

## 4. Hidden bits 与连续噪声

论文使用：

\[ N_h=H,d_e,B_q \]

-   `H`：动作预测 horizon。
-   `d_e`：由能量模型表示的噪声 / 动作维度数。
-   `B_q`：每个连续维度使用的 Gray-code bits。
-   `d_a`：policy 的完整动作维度，且 `d_e ≤ d_a`。

论文报告的配置包括：

  场景              `d_a`   `H`   `B_q`   `N_h`
  --------------- ------- ----- ------- -------
  LIBERO 单臂           7    10      14     980
  RoboTwin 双臂        14    10       7     980

这些是论文中的实验配置，不是 SO-101 单臂或双臂的默认参数。SO-101
必须根据实际 policy source/action schema 重新确定。

Gray-code 解码后，将整数映射到 Gaussian 分位数中点：

\[
`\epsilon`{=tex}=`\Phi`{=tex}\^{-1}`\left`{=tex}(`\frac{\kappa+1/2}{2^{B_q}}`{=tex}`\right`{=tex})
\]

其中 `Phi^{-1}`
是标准正态分布的反累积分布函数。未被建模的其余维度按论文配置使用独立标准
Gaussian noise。具体 bit ordering、Gray-code convention
和未建模维度处理必须通过论文 / 作者实现确认。

## 5. Candidate scoring 与训练损失

对每个 demonstration： 1. 生成一组候选二进制状态。 2.
候选集合包含当前能量模型建议的低能量状态和随机状态。 3.
将候选状态解码为连续初始噪声。 4. 将每个噪声输入冻结的 Flow Matching
policy。 5. 将生成动作与 demonstration action 比较，得到候选质量。 6.
把候选质量转换为 target distribution。 7. 用能量 softmax 得到模型预测
distribution。 8. 使用 listwise cross entropy 训练 CBM。

候选动作误差的概念形式：

\[ e_k=`\frac{1}{H d_e}`{=tex}\|`\hat `{=tex}a\_{k,e}-a\^\*\_e\|\_F\^2
\]

target distribution：

\[ w_k=`\frac{\exp(-\tilde e_k/T_e)}`{=tex}
{`\sum`{=tex}\_j`\exp`{=tex}(-`\tilde `{=tex}e_j/T_e)} \]

模型分布：

\[ p\_{`\psi`{=tex},k}= `\frac{\exp[-E_\psi(z,h_k)]}`{=tex}
{`\sum`{=tex}\_j`\exp[-E_\psi(z,h_j)]`{=tex}} \]

listwise loss：

\[ L=-`\sum`{=tex}*k
w_k`\log `{=tex}p*{`\psi`{=tex},k}+`\lambda `{=tex}R(`\psi`{=tex}) \]

以上是实现理解的结构化表达。误差标准化、温度、正则项、候选数量和采样比例等具体实现值，应以论文和作者配置为准。

## 6. SA 与 CIM

### SA：Simulated Annealing

SA 是经典随机优化算法。给定 Ising / QUBO 能量，随机翻转一个或多个 bit /
spin： - 能量降低则接受； - 能量升高时以温度相关概率接受； -
随温度下降，接受较差状态的概率减小。

常见接受概率：

\[
P(`\mathrm{accept}`{=tex})=`\min`{=tex}(1,`\exp`{=tex}(-`\Delta `{=tex}E/T))
\]

SA 可在普通计算机上运行，不需要量子设备。它是当前项目首先实现的求解器。

### CIM：Coherent Ising Machine

CIM 是利用相干光学振荡器等物理系统求解 Ising 优化问题的设备。Boltz-Flow
将条件能量转换为 Ising 系数，再交给 CIM 搜索低能量状态。

CIM 不是 gate-based quantum circuit，也不等于 Grover amplitude
amplification。没有物理 CIM 访问权限时，不得将软件模拟或 SA 结果写成 CIM
结果。

### 两者比较时必须记录

-   同一个 Ising instance / 同一组系数。
-   reads / sweeps / iterations。
-   energy achieved。
-   success probability。
-   wall-clock solver time。
-   host-side encoding / communication overhead。
-   最终候选状态的质量。

不能只比较某一方的内部迭代次数并据此宣称整体速度更快。

## 7. LIBERO 与 RoboTwin 的角色

-   **LIBERO**：标准化机器人操作仿真
    benchmark，论文用于单臂实验与主要成功率对比。
-   **RoboTwin 2.0**：论文用于双臂操作实验的仿真 benchmark。
-   **LeRobot**：机器人学习软件框架，不等同于一个仿真器。
-   **SO-101**：LeRobot 生态支持的机械臂平台；本项目 Phase 3
    只使用其仿真模型 / 仿真任务，不连接真机。

论文 LIBERO 的动作维度和 RoboTwin 的双臂动作维度不同。Phase 3
迁移时必须分别核对 SO-101 单臂与双臂模型的 observation/action schema。

## 8. 外部参考

-   Boltz-Flow arXiv： https://arxiv.org/abs/2611.31038
-   Boltz-Flow HTML： https://arxiv.org/html/2611.31038
-   OpenPI： https://github.com/Physical-Intelligence/openpi
-   LeRobot： https://github.com/huggingface/lerobot
-   LeRobot SO-101 文档： https://huggingface.co/docs/lerobot/so101
-   LeRobot π0.5 文档： https://huggingface.co/docs/lerobot/pi05
-   LIBERO 项目： https://libero-project.github.io/
-   RoboTwin：需核对论文引用的具体版本、代码仓库和 benchmark
    配置，不得仅凭名称猜测版本。
