# 贝叶斯DDQN实验指南

本文档说明如何使用贝叶斯信念系统进行DDQN算法的对比实验。

## 功能概述

贝叶斯信念系统通过以下方式弥补通信故障时丢失的信息：

1. **位置信息估计**：使用高斯分布估计其他UAV的位置
2. **任务偏好估计**：使用狄利克雷分布估计其他UAV的任务选择偏好
3. **置信度计算**：基于通信历史、时间因素等计算估计的可信度

## 快速开始

### 1. 基础实验对比

```bash
# 模式1: 无通信 ( --mode no_comm )
python run_bayesian_ddqn.py --mode no_comm --episodes 100 --steps 200 --seed 42

# 模式2: 有通信无故障无贝叶斯 ( --mode comm_no_failure )
python run_bayesian_ddqn.py --mode comm_no_failure --episodes 100 --steps 200 --seed 42

# 模式3: 有通信有故障无贝叶斯 ( --mode comm_failure_no_bayesian )
python run_bayesian_ddqn.py --mode comm_failure_no_bayesian --episodes 100 --steps 200 --failure-rate 0.1 --seed 42

# 模式4：有通信有故障有贝叶斯 ( --mode comm_failure_bayesian )
python run_bayesian_ddqn.py --mode comm_failure_bayesian --episodes 100 --steps 200 --failure-rate 0.1 --seed 42
```

### 2. 不同通信失败率实验

```bash
# 低失败率 (10%)
python run_bayesian_ddqn.py --bayesian --failure-rate 0.1 --seed 42

# 中等失败率 (30%)
python run_bayesian_ddqn.py --bayesian --failure-rate 0.3 --seed 42

# 高失败率 (50%)
python run_bayesian_ddqn.py --bayesian --failure-rate 0.5 --seed 42
```

### 3. 多种子实验（提高结果可靠性）

```bash
# 使用不同随机种子进行多次实验
for seed in 42 123 456 789 999; do
    python run_bayesian_ddqn.py --bayesian --seed $seed
    python run_bayesian_ddqn.py --seed $seed
done
```

## 配置文件说明

在 `config/config.py` 中可以调整以下关键参数：

```python
# 贝叶斯信念系统开关
self.ENABLE_BAYESIAN_BELIEF = True/False

# 通信功能开关
self.ENABLE_COMMUNICATION = True/False

# 通信失败率
self.COMMUNICATION_FAILURE_RATE = 0.1  # 10%失败率
```

## 贝叶斯信念系统工作原理

### 1. 位置估计
- 使用高斯分布 N(μ, σ²) 维护对其他UAV位置的信念
- 通信成功时：更新均值μ为真实位置，方差σ²重置为低值
- 通信失败时：方差σ²随时间增长，反映不确定性增加

### 2. 任务偏好估计
- 使用狄利克雷分布 Dir(α) 维护对其他UAV任务选择偏好的信念
- 观察到动作时：增加对应动作的α参数
- 预测动作时：从狄利克雷分布采样得到动作概率

### 3. 置信度计算
- 基于以下因素计算综合置信度：
  - 基础置信度（通信成功历史）
  - 位置不确定性（位置方差）
  - 时间因素（距离上次通信的时间）
  - 通信成功因子（最近通信成功率）

## 预期实验结果

1. **贝叶斯DDQN vs 标准DDQN**：在有通信失败的情况下，贝叶斯版本应该表现更好
2. **不同失败率**：失败率越高，贝叶斯系统的优势越明显
3. **收敛速度**：贝叶斯系统可能在早期训练阶段收敛更快

## 结果分析建议

1. **关注指标**：
   - 总奖励（Total Reward）
   - 任务完成率（Task Completion Rate）
   - 能耗效率（Energy Efficiency）
   - 收敛速度（Episodes to Convergence）

2. **对比维度**：
   - 不同通信失败率下的性能
   - 不同随机种子下的稳定性
   - 训练过程中的学习曲线

3. **统计分析**：
   - 使用多个随机种子计算均值和标准差
   - 进行显著性检验验证改进效果

## 故障排除

### 常见问题

1. **导入错误**：确保所有依赖包已安装
2. **CUDA错误**：如果没有GPU，系统会自动使用CPU
3. **内存不足**：可以减少batch_size或replay_buffer_size

### 调试建议

1. 先运行较少的episodes测试配置是否正确
2. 检查日志输出确认贝叶斯系统是否正确启用
3. 使用相同随机种子确保结果可重复

## 进阶使用

### 自定义贝叶斯参数

可以在 `algorithms/be_dqn_family/belief_system.py` 中调整：

- 初始位置方差
- 置信度衰减率
- 狄利克雷分布平滑参数

### 添加新的估计策略

可以扩展 `BeliefSystem` 类添加更复杂的估计算法，如：
- 卡尔曼滤波器用于位置预测
- 更复杂的任务偏好学习模型