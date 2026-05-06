# BE-DDQN算法技术细节整理

## 1. 系统架构概述

### 1.1 核心组件
- **多智能体DDQN框架**: 基于Double DQN的分布式强化学习算法
- **贝叶斯信念模块**: 使用狄利克雷分布建模邻居UAV的行为偏好
- **通信失效处理**: 智能化的通信失败恢复机制
- **动作掩码机制**: 基于约束的动作空间过滤

### 1.2 系统参数配置
```python
# 环境参数
MAP_SIZE = (1000, 1000)  # 地图尺寸 (m)
N_UAVS = 4              # UAV数量
N_TASKS = 40            # 任务数量
MAX_STEPS_PER_EPISODE = 500  # 每轮最大步数
FLIGHT_SPEED = 25.0     # 飞行速度 (m/s)
COMMUNICATION_RANGE = 300.0  # 通信范围 (m)
COMMUNICATION_FAILURE_RATE = 0.3  # 通信失败率

# 任务参数
TASK_DATA_SIZE_RANGE = (200, 400)  # 任务数据量范围 (MB)
TASK_PRIORITY_RANGE = (1, 5)       # 任务优先级范围
DATA_COLLECTION_RATE = 10.0        # 数据收集速率 (MB/step)
TARGET_TOTAL_DATA = 12000          # 总目标数据量 (MB)
```

## 2. Dec-POMDP建模细节

### 2.1 状态空间定义

#### 全局状态 s ∈ S
```python
# UAV状态 (每个UAV i)
uav_state_i = {
    'position': (x_i, y_i),           # 位置坐标 [0,1000]²
    'battery': b_i,                   # 剩余电量 [0,1000]
    'current_task': κ_i,              # 当前任务ID ∪ {null}
    'task_progress': ρ_i              # 任务进度 [0,1]
}

# 任务状态 (每个任务 j)
task_state_j = {
    'position': (x_j, y_j),           # 任务位置 [0,1000]²
    'data_size': d_j,                 # 数据量 [200,400] MB
    'priority': pr_j,                 # 优先级 [1,5]
    'completed': η_j,                 # 完成状态 {False, True}
    'progress': ρ_j                   # 执行进度 [0,1]
}
```

#### 局部观测空间 o^i ∈ Ω
```python
# 状态维度计算
STATE_DIM_NO_COMM = 4 + N_TASKS * 3  # 自身状态(4) + 任务信息(3*N_TASKS)
STATE_DIM_WITH_COMM = STATE_DIM_NO_COMM + N_UAVS * 12  # 额外通信信息

observation_i = {
    # 自身信息 (4维)
    'self_info': [x_i, y_i, battery_i, current_task_i],
    
    # 任务信息 (3*N_TASKS维)
    'task_info': [
        [x_j, y_j, completed_j] for j in range(N_TASKS)
    ],
    
    # 通信信息 (12*N_UAVS维，仅在通信开启时)
    'communication_info': [
        pooled_neighbor_features_k for k in neighbors
    ]
}
```

### 2.2 动作空间定义
```python
ACTION_DIM = N_TASKS + 3  # 任务选择 + 控制动作

action_space = {
    # 任务选择动作 (0 ~ N_TASKS-1)
    'select_task_j': j,  # j ∈ [0, N_TASKS-1]
    
    # 控制动作
    'continue_task': N_TASKS,      # 继续当前任务
    'abandon_task': N_TASKS + 1,   # 放弃当前任务  
    'wait': N_TASKS + 2            # 悬停等待
}

# 动作掩码约束
def generate_action_mask(uav_state, tasks):
    mask = [0] * ACTION_DIM
    
    # 任务选择约束
    for task_id in range(N_TASKS):
        if not tasks[task_id].completed and battery_sufficient(task_id):
            mask[task_id] = 1
    
    # 控制动作约束
    mask[N_TASKS] = 1 if uav_state.current_task else 0  # continue
    mask[N_TASKS + 1] = 1  # abandon (always available)
    mask[N_TASKS + 2] = 1  # wait (always available)
    
    return mask
```

### 2.3 奖励函数设计
```python
def calculate_reward(uav_i, action, env_state):
    reward = 0.0
    
    # 1. 任务完成奖励
    if task_completed:
        R_completion = task.data_size * task.priority * 0.1
        reward += R_completion
    
    # 2. 进度奖励
    if task_in_progress:
        R_progress = progress_increase * task.priority * 0.05
        reward += R_progress
    
    # 3. 能耗惩罚
    energy_consumed = calculate_energy_consumption(uav_state)
    R_energy = -energy_consumed * 0.001
    reward += R_energy
    
    # 4. 冲突惩罚
    if task_conflict_detected:
        R_penalty = -10.0
        reward += R_penalty
    
    # 5. 奖励塑形 (移动奖励)
    if moving_towards_task:
        distance_reward = -distance_to_task * 0.001
        reward += distance_reward
    
    return reward
```

## 3. 贝叶斯信念模块 (Bayesian Belief Module)

### 3.1 信念系统架构
```python
class BeliefSystem:
    def __init__(self, n_uavs, action_dim):
        self.neighbor_beliefs = {
            neighbor_id: {
                # 位置信念 (高斯分布)
                'position': {
                    'mean': (500.0, 500.0),    # 初始位置估计
                    'variance': 200.0          # 位置不确定性
                },
                
                # 任务偏好信念 (狄利克雷分布)
                'task_preference': {
                    'alpha': np.ones(action_dim),  # 狄利克雷参数
                    'total_observations': 0        # 观测总数
                },
                
                # 时间和置信度信息
                'last_comm_time': 0.0,
                'confidence': 0.5,
                'current_task': None,
                'consecutive_failures': 0
            }
        }
```

### 3.2 信念更新机制

#### 真实观测更新
```python
def update_with_real_observation(self, neighbor_id, real_data):
    belief = self.neighbor_beliefs[neighbor_id]
    
    # 位置信念更新
    belief['position']['mean'] = real_data['position']
    belief['position']['variance'] = 1.0  # 重置不确定性
    
    # 任务偏好更新 (狄利克雷)
    if 'last_action' in real_data:
        action_id = real_data['last_action']
        belief['task_preference']['alpha'][action_id] += 1.0
        belief['task_preference']['total_observations'] += 1
    
    # 置信度更新
    belief['confidence'] = 1.0
    belief['consecutive_failures'] = 0
```

#### 预测更新 (通信失败时)
```python
def predict_without_observation(self, neighbor_id):
    belief = self.neighbor_beliefs[neighbor_id]
    dt = self.current_time - belief['last_comm_time']
    
    # 位置不确定性增长
    v_max = 25.0  # 最大飞行速度
    variance_increment = min((v_max * dt) ** 2 * 0.05, 50.0)
    belief['position']['variance'] += variance_increment
    belief['position']['variance'] = min(belief['position']['variance'], 200.0)
    
    # 置信度衰减
    lambda_decay = 0.005
    belief['confidence'] *= np.exp(-lambda_decay * dt)
    belief['confidence'] = max(belief['confidence'], 0.3)
    
    # 任务推理 (基于历史轨迹)
    if dt > 15 and len(belief['action_history']) > 0:
        recent_actions = belief['action_history'][-5:]
        inferred_task = max(set(recent_actions), key=recent_actions.count)
        belief['current_task'] = inferred_task
        belief['confidence'] = 0.4
```

### 3.3 邻居行为预测
```python
def predict_neighbor_action(self, neighbor_id, available_tasks):
    belief = self.neighbor_beliefs[neighbor_id]
    alpha = belief['task_preference']['alpha']
    confidence = belief['confidence']
    
    # 狄利克雷分布采样
    if belief['task_preference']['total_observations'] >= 3:
        # 添加平滑项
        smoothed_alpha = alpha + 2.0
        action_probs = np.random.dirichlet(smoothed_alpha)
    else:
        # 使用均匀分布
        action_probs = np.ones(self.action_dim) / self.action_dim
    
    # 置信度加权
    if confidence < 0.6:
        uniform_probs = np.ones(self.action_dim) / self.action_dim
        blend_factor = max(0.3, confidence)
        action_probs = blend_factor * action_probs + (1 - blend_factor) * uniform_probs
    
    return action_probs
```

## 4. Double DQN网络架构

### 4.1 网络结构
```python
class DQNNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dims=[512, 256, 128]):
        super().__init__()
        
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)  # 防过拟合
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, action_dim))
        self.network = nn.Sequential(*layers)
        
        # Xavier初始化
        self.apply(self._init_weights)
```

### 4.2 DDQN算法参数
```python
DDQN_CONFIG = {
    'learning_rate': 3e-4,
    'gamma': 0.95,                    # 折扣因子
    'epsilon_start': 1.0,
    'epsilon_min': 0.01,
    'epsilon_decay': 0.9995,          # 探索衰减
    'replay_buffer_size': 50000,
    'batch_size': 64,
    'train_every_steps': 4,
    'target_update_freq': 500,        # 目标网络更新频率
    'tau': 0.005,                     # 软更新参数
    'grad_clip': 10.0                 # 梯度裁剪
}
```

### 4.3 经验回放机制
```python
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)
    
    def store(self, experience):
        # 存储 (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
```

## 5. 通信处理机制

### 5.1 通信数据结构
```python
communication_data = {
    'sender_id': int,
    'step_idx': int,
    'position': (float, float),
    'last_action_task': int,
    'confidence': float
}
```

### 5.2 通信失败处理策略
```python
def process_communication_failure(self, agent_id, observations):
    if self.enable_bayesian:
        # 贝叶斯模式：使用信念系统预测
        predicted_pos = self.belief_systems[agent_id].get_neighbor_state_estimate(neighbor_id)
        failed_comm_data = {
            'position': predicted_pos['position'],
            'confidence': 0.7,  # 较高置信度
            'last_action_task': predicted_pos.get('current_task', -1)
        }
    else:
        # 非贝叶斯模式：使用地图中心附近随机位置
        map_center = (500.0, 500.0)
        noise = np.random.normal(0, 50, 2)
        random_pos = (map_center[0] + noise[0], map_center[1] + noise[1])
        failed_comm_data = {
            'position': random_pos,
            'confidence': 0.3,  # 较低置信度
            'last_action_task': -1
        }
    
    return failed_comm_data
```

### 5.3 通信历史管理
```python
def update_communication_history(self, communication_data):
    sender_id = communication_data["sender_id"]
    
    # 维护固定长度的通信历史 (8条记录)
    if sender_id not in self.communication_history:
        default_record = {
            "sender_id": sender_id,
            "step_idx": 0,
            "position": [0.0, 0.0],
            "last_action_task": -1,
            "confidence": 0.0
        }
        self.communication_history[sender_id] = deque([default_record] * 8, maxlen=8)
    
    # 添加新记录
    self.communication_history[sender_id].append(communication_data)
```

## 6. 特征工程

### 6.1 任务特征展开
```python
def expand_task_features(self, task_id, observation):
    """将任务ID展开为4维连续特征向量"""
    if task_id is None or task_id < 0:
        return [0.0, 0.0, 0.0, 0.0]
    
    task = get_task_by_id(task_id, observation['task_info'])
    
    # 归一化特征
    pos_x_norm = task['position'][0] / MAP_SIZE[0]
    pos_y_norm = task['position'][1] / MAP_SIZE[1]
    priority_norm = task['priority'] / 5.0
    remaining_norm = (task['data_size'] - 200.0) / 200.0
    
    return [pos_x_norm, pos_y_norm, priority_norm, remaining_norm]
```

### 6.2 邻居特征池化
```python
def build_neighbor_pooled_feature(self, communication_datas, observation):
    """将邻居通信历史压缩为固定长度特征"""
    f = 6  # 每条记录6维：task_features(4) + position(2)
    arr = np.zeros((8, f), dtype=np.float32)
    
    for t_idx in range(8):
        record = communication_datas[t_idx]
        
        # 位置特征
        pos_x = record['position'][0] / MAP_SIZE[0]
        pos_y = record['position'][1] / MAP_SIZE[1]
        
        # 任务特征
        task_feats = self.expand_task_features(record['last_action_task'], observation)
        
        # 合并特征
        arr[t_idx] = task_feats + [pos_x, pos_y]
    
    # Last + Mean 池化
    last_features = arr[-1]
    mean_features = arr.mean(axis=0)
    
    return np.concatenate([last_features, mean_features])  # 12维输出
```

## 7. 能耗模型

### 7.1 物理能耗计算
```python
class EnergyModel:
    def __init__(self):
        # 旋翼无人机物理参数
        self.v_tip = 120.0      # 桨叶尖速度 m/s
        self.v_0 = 4.03         # 悬停诱导速度 m/s
        self.d_0 = 0.6          # 机身阻力比
        self.rho = 1.225        # 空气密度 kg/m³
        self.A = 0.503          # 旋翼圆盘面积 m²
        self.P_0 = 79.2563      # 桨叶轮廓功率常数
        self.P_1 = 88.6279      # 悬停诱导功率常数
        self.P_comm = 5.0       # 通信功率 W
        self.ENERGY_SCALE = 0.01 # 能耗缩放因子
    
    def calculate_energy_consumption(self, uav_state):
        if uav_state == 'is_flying':
            return self.calculate_propulsion_power() * self.ENERGY_SCALE
        elif uav_state == 'is_collecting_data':
            hover_power = self.calculate_hovering_power()
            comm_power = self.calculate_communication_power()
            return (hover_power + comm_power) * self.ENERGY_SCALE
        elif uav_state == 'is_hovering':
            return self.calculate_hovering_power() * self.ENERGY_SCALE
```

## 8. 训练流程

### 8.1 训练循环
```python
def run_episode(self, episode):
    observations = self.env.reset()
    episode_reward = 0.0
    step_count = 0
    
    while not done and step_count < MAX_STEPS:
        # 1. 通信阶段
        communication_status = self.env.pre_step()
        all_communication_datas = self.env.perform_communication()
        
        # 2. 处理通信失败 (贝叶斯估计)
        if self.enable_bayesian:
            processed_comm = self.algorithm._process_communication_with_bayesian(
                all_communication_datas, communication_status, observations
            )
        else:
            processed_comm = all_communication_datas
        
        # 3. 动作选择
        actions, next_comm_info = self.algorithm.select_actions(
            observations, processed_comm
        )
        
        # 4. 环境交互
        next_observations, rewards, done = self.env.step(actions)
        
        # 5. 存储经验
        for i in range(self.n_agents):
            experience = (
                observations[i], actions[i], rewards[i], 
                next_observations[i], done
            )
            self.algorithm.agents[i].store_experience(experience)
        
        # 6. 训练网络
        if step_count % TRAIN_EVERY_STEPS == 0:
            self.algorithm.train_step()
        
        # 7. 更新信念系统
        if self.enable_bayesian:
            for i in range(self.n_agents):
                self.algorithm.belief_systems[i].update_after_step(
                    i, processed_comm[i]
                )
        
        observations = next_observations
        episode_reward += sum(rewards)
        step_count += 1
    
    return episode_data
```

### 8.2 性能指标
```python
performance_metrics = {
    'completion_rate': completed_tasks / total_tasks,
    'efficiency': total_data_collected / total_energy_consumed,
    'average_episode_length': step_count,
    'communication_success_rate': successful_comms / total_comm_attempts,
    'conflict_rate': conflicted_tasks / total_tasks,
    'convergence_episode': find_convergence_point(episode_logs)
}
```

## 9. 实验配置

### 9.1 场景设置
```python
# 任务分布：聚类生成
cluster_centers = [(250, 250), (250, 750), (750, 250), (750, 750)]
tasks_per_cluster = int(N_TASKS * 0.7)  # 70%聚类任务

# UAV初始位置：靠近聚类中心
for i in range(N_UAVS):
    center = cluster_centers[i % len(cluster_centers)]
    dx, dy = np.random.uniform(-60, 60, 2)
    initial_pos = (center[0] + dx, center[1] + dy)
```

### 9.2 对比实验设置
```python
experiment_modes = {
    'BE-DDQN_full': {
        'enable_communication': True,
        'enable_bayesian': True
    },
    'DDQN_comm_no_bayesian': {
        'enable_communication': True, 
        'enable_bayesian': False
    },
    'DDQN_no_comm': {
        'enable_communication': False,
        'enable_bayesian': False
    }
}
```

## 10. 算法复杂度分析

### 10.1 时间复杂度
- **状态构建**: O(N_TASKS + N_UAVS)
- **贝叶斯更新**: O(N_UAVS × ACTION_DIM)
- **网络前向传播**: O(STATE_DIM × HIDDEN_DIM)
- **经验回放训练**: O(BATCH_SIZE × NETWORK_PARAMS)

### 10.2 空间复杂度
- **状态空间**: O(STATE_DIM) = O(N_TASKS + N_UAVS)
- **信念系统**: O(N_UAVS × ACTION_DIM)
- **经验回放缓冲区**: O(BUFFER_SIZE × STATE_DIM)
- **网络参数**: O(NETWORK_PARAMS)

## 11. 关键创新点

1. **贝叶斯信念补全**: 使用狄利克雷分布建模邻居行为偏好，在通信失败时提供智能估计
2. **自适应通信处理**: 根据置信度动态调整通信失败时的数据质量
3. **多层特征融合**: 结合自身状态、任务信息和邻居通信历史的综合特征表示
4. **约束感知决策**: 通过动作掩码机制确保决策的可行性和安全性
5. **能耗感知奖励**: 基于物理模型的精确能耗计算和奖励设计

这些技术细节为您的BE-DDQN算法论文提供了完整的实现基础，可以根据需要进一步细化和扩展相关章节。