# 多智能体DQN系列算法

## 概述

本模块实现了支持多种DQN算法的多智能体系统，包括：
- **DQN**: Deep Q-Network
- **DDQN**: Double Deep Q-Network  
- **DRQN**: Deep Recurrent Q-Network
- **DDRQN**: Double Deep Recurrent Q-Network (推荐)

## 核心特性

### 1. 算法切换
- 支持运行时切换不同的DQN算法类型
- 统一的接口，不同算法间无缝切换
- 通过配置参数 `ALGORITHM_TYPE` 设置

### 2. 智能动作选择
- **执行中的无人机**: 自动选择"继续"动作
- **空闲无人机**: 通过DQN算法选择最优动作
- 动作空间: `[0, N_TASKS-1]` (任务ID) + `N_TASKS` (继续) + `N_TASKS+1` (等待)

### 3. 通信信息处理
- 自动生成下一步的通信信息
- 将动作转换为实际任务ID:
  - 任务选择 → 对应任务ID
  - 继续动作 → 当前执行的任务ID
  - 等待动作 → -1

## 使用方法

### 基本配置

```python
class Config:
    def __init__(self):
        # 基本参数
        self.N_UAVS = 4          # 无人机数量
        self.N_TASKS = 10        # 任务数量
        self.ALGORITHM_TYPE = 'DDRQN'  # 算法类型
        self.ENABLE_COMMUNICATION = True  # 启用通信
        
        # 网络参数
        self.STATE_DIM = 64
        self.ACTION_DIM = self.N_TASKS + 2
        self.HIDDEN_DIM = 128
        self.LEARNING_RATE = 0.001
        
        # 训练参数
        self.GAMMA = 0.99
        self.EPSILON_START = 1.0
        self.EPSILON_END = 0.01
        self.EPSILON_DECAY = 0.995
        self.BUFFER_SIZE = 10000
        self.BATCH_SIZE = 32
        self.TARGET_UPDATE_FREQ = 100
```

### 创建算法实例

```python
from agents_algorithm import MADQNAlgorithm

config = Config()
algorithm = MADQNAlgorithm(config)
```

### 观测数据格式

每个无人机的观测数据应包含以下字段：

```python
observation = {
    'uav_id': 0,                    # 无人机ID
    'step_idx': 10,                 # 当前步数
    'position': [0.5, 0.3],         # 位置坐标
    'current_task': 2,              # 当前任务ID (-1表示空闲)
    'state': np.array([...]),       # 状态向量
    'completed_tasks': {0, 1, 2},   # 已完成任务集合
    'communication_results': {}     # 通信结果
}
```

### 动作选择

```python
# 为所有无人机选择动作
actions, communication_info = algorithm.select_actions(observations)

# actions: 每个无人机的动作
# communication_info: 生成的通信信息，用于下一步
```

### 算法切换

```python
# 查看当前算法
print(algorithm.get_algorithm_type())  # 输出: DDRQN

# 切换算法
algorithm.set_algorithm_type('DDQN')
print(algorithm.get_algorithm_type())  # 输出: DDQN
```

### 训练更新

```python
# 准备经验数据
experiences = []
for uav_id in range(config.N_UAVS):
    experience = (state, action, reward, next_state, done)
    experiences.append((uav_id, experience))

# 更新所有智能体
result = algorithm.update(experiences)
print(result)  # {'average_loss': 0.1, 'average_epsilon': 0.5, ...}
```

### 模型保存和加载

```python
# 保存模型
algorithm.save_models('./models/checkpoint_1000')

# 加载模型
algorithm.load_models('./models/checkpoint_1000')
```

## 动作逻辑说明

### 动作选择规则

1. **正在执行任务的无人机**:
   - 自动选择动作 `N_TASKS` (继续)
   - `actual_task_id` = 当前任务ID

2. **空闲无人机**:
   - 通过DQN算法选择动作
   - 动作转换规则:
     - `action < N_TASKS`: 选择任务，`actual_task_id = action`
     - `action == N_TASKS`: 继续，`actual_task_id = current_task`
     - `action == N_TASKS + 1`: 等待，`actual_task_id = -1`

### 通信信息格式

生成的通信信息包含：

```python
communication_info = {
    'sender_id': 0,              # 发送者ID
    'step_idx': 10,              # 步数
    'position': [0.5, 0.3],      # 位置
    'last_action_task': 2,       # 实际任务ID
    'confidence': 0.8            # 置信度
}
```

## 支持的算法对比

| 算法 | 特点 | 适用场景 |
|------|------|----------|
| DQN | 基础深度Q学习 | 简单环境，快速训练 |
| DDQN | 双网络，减少过估计 | 中等复杂度环境 |
| DRQN | 循环网络，处理序列 | 部分可观测环境 |
| DDRQN | 双网络+循环，最强性能 | 复杂多智能体环境(推荐) |

## 注意事项

1. **算法切换**: 切换算法类型会重新创建所有智能体，之前的训练状态会丢失
2. **序列输入**: DRQN和DDRQN需要序列输入，但输入格式与其他算法保持一致
3. **通信开关**: 可通过 `ENABLE_COMMUNICATION` 控制是否使用通信信息
4. **模型兼容性**: 不同算法的模型文件不兼容，切换算法后需重新训练

## 示例代码

完整的使用示例请参考 `example_usage.py` 文件。