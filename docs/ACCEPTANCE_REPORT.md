# ACCEPTANCE_REPORT.md --- 预期验收报告

**项目：** Boltz-Flow 复现与 SO-101 单臂 / 双臂仿真迁移\
**说明：** 本文件是验收模板，不代表实验已经完成。

## 1. 总体状态

  --------------------------------------------------------------------------
  阶段                    预期结果                   状态
  ----------------------- -------------------------- -----------------------
  Phase 0                 Ubuntu 24.04               NOT RUN
                          环境可复现，OpenPI /       
                          LeRobot 版本固定，π0.5     
                          推理已实测                 

  Phase 1                 独立 CBM + SA 实现，LIBERO NOT RUN
                          baseline 与方法对照        

  Phase 2                 与作者代码逐模块对照；有   WAITING FOR AUTHOR CODE
                          CIM 访问才报告 CIM         

  Phase 3                 SO-101 单臂 /              NOT RUN
                          双臂仿真迁移与对照实验     

  Future Quantum TAMP     仅保留研究规划             OUT OF SCOPE

  Future Whole-Body       仅保留研究规划             OUT OF SCOPE
  --------------------------------------------------------------------------

## 2. 环境验收

  项目             需要提供的证据                           结果
  ---------------- ---------------------------------------- ------
  OS               Ubuntu 24.04 版本                        
  NVIDIA driver    `nvidia-smi`                             
  CUDA             driver/runtime/toolkit 版本              
  RTX 5070 Ti      12GB，推理峰值显存                       
  RTX 4090D #1     24GB，训练峰值显存                       
  RTX 4090D #2     24GB，训练峰值显存                       
  Python           各环境版本                               
  OpenPI commit    Git SHA                                  
  LeRobot commit   Git SHA                                  
  LIBERO version   commit / release                         
  π0.5 inference   batch、dtype、图像尺寸、延迟、峰值显存   

## 3. 算法实现验收

  模块                   验收证据                                               PASS?
  ---------------------- ------------------------------------------------------ -------
  Condition encoder      输入输出结构与 tensor shape 已记录                     
  CBM energy             与 reference energy 数值一致                           
  Binary hidden states   shape 与取值正确                                       
  QUBO / Ising           bit-spin 转换后能量排序一致                            
  Gray-code codec        encode/decode 单元测试通过                             
  Gaussian quantile      中点分位数正确且无 NaN/Inf                             
  Candidate generator    低能量与随机候选比例有记录                             
  Frozen policy          π0.5 参数未更新                                        
  Candidate score        action dimension / normalization 正确                  
  Listwise loss          候选误差越低，target weight 越高                       
  SA                     小规模实例与 brute force 对照                          
  Logging                config、seed、loss、energy、latency、checkpoint 完整   

## 4. LIBERO 结果

以下为论文参考数值；"本地结果"必须来自实际 episode 记录。

  方法                                   论文参考成功率   本地结果   差异（百分点）
  ------------------------------------ ---------------- ---------- ----------------
  π0.5 Gaussian baseline                         94.65%            
  CBM + SA training + SA inference               98.10%            
  CBM + CIM training + SA inference               98.6%            
  CBM + CIM training + CIM inference              99.0%            

必须同时报告： - LIBERO commit / suite。 - checkpoint。 - action
prediction horizon 与 execution horizon。 - 每个 task 的 rollout
数量。 - seeds。 - candidate 数量、hidden bits 数量、`d_e`、`B_q`。 - SA
reads / sweeps / temperature schedule。 - CBM training steps、batch
size、optimizer、learning rate。 - policy latency、solver latency、GPU
peak memory。 - 每个 episode 的成功 / 失败记录。

不得把论文数值填入本地结果栏。

## 5. SO-101 仿真迁移验收

### 仿真环境与模型

  项目                 证据                           结果
  -------------------- ------------------------------ ------
  仿真器与版本         版本、安装方式                 
  SO-101 单臂模型      模型来源、关节顺序、夹爪定义   
  SO-101 双臂模型      左右臂关节、夹爪、坐标系       
  控制频率             仿真 step / policy frequency   
  Observation schema   相机、关节、夹爪、其他状态     
  Action schema        左右臂 action 维度与范围       
  Normalization        统计量与来源                   
  Reset / success      可重复 reset 和 success 判定   

### 迁移对照结果

  配置          方法                任务成功率   完成时间   Policy latency   SA latency
  ------------- ----------------- ------------ ---------- ---------------- ------------
  SO-101 单臂   Gaussian source                                                     N/A
  SO-101 单臂   CBM + SA                                                   
  SO-101 双臂   Gaussian source                                                     N/A
  SO-101 双臂   CBM + SA                                                   

双臂任务若没有可用模型或接口，应标记
BLOCKED，并提供具体原因；不得编造双臂结果。

## 6. 研究表述与边界验收

-   [ ] 论文模型始终称为 CBM，而非 QBM。
-   [ ] SA 实验没有被描述为 CIM 实验。
-   [ ] 没有声称 Boltz-Flow 已实现 gate-based quantum circuit。
-   [ ] 没有声称 CIM coherent 等于 Grover amplitude amplification。
-   [ ] 没有把仿真结果描述成真机实验。
-   [ ] 没有把 SO-101 仿真结果描述成 LIBERO 官方 benchmark 结果。
-   [ ] 没有在当前 Phase 3 偷偷加入 Quantum TAMP / WBC 研究任务。

## 7. 最终阶段判定

**Phase 0：** PASS / FAIL / BLOCKED\
证据：

**Phase 1：** PASS / FAIL / BLOCKED\
证据：

**Phase 2：** PASS / FAIL / BLOCKED\
证据：

**Phase 3：** PASS / FAIL / BLOCKED\
证据：

## **论文复现差异：**

## **当前阻塞：**

## **建议下一步：**
