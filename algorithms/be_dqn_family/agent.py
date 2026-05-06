#!/usr/bin/env python3
"""
@Time    : 2025/7/16 15:32
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : agent.py
@Description: DQN系列算法智能体实现 (DQN, DDQN, DRQN, DDRQN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Tuple, Optional, List
from collections import deque
from copy import deepcopy

from .dqn_network import DQNNetwork, EnhancedDRQNNetwork
from .replay_buffer import ReplayBuffer
from .sequential_buffer import SequentialReplayBuffer, CommunicationSequentialBuffer
from .prioritized_replay_buffer import PrioritizedReplayBuffer


class BaseAgent:
    """基础智能体类，包含所有算法的共同功能"""
    
    def __init__(self, agent_id: int, config):
        self.agent_id = agent_id
        self.config = config
        self.device = config.DEVICE
        
        # 通信开关控制
        self.enable_communication = self.config.ENABLE_COMMUNICATION
        self.communication_failure_rate = self.config.COMMUNICATION_FAILURE_RATE
        
        # 基础参数 - 根据通信开关选择状态维度
        if self.enable_communication:
            self.state_dim = getattr(config, 'STATE_DIM', config.STATE_DIM_WITH_COMM)
        else:
            self.state_dim = getattr(config, 'STATE_DIM', config.STATE_DIM_NO_COMM)
        self.action_dim = config.ACTION_DIM
        
        # 训练参数 - 直接从config获取算法特定配置
        algorithm_config = config.get_algorithm_config()
        self.epsilon = algorithm_config.get('epsilon_start', 1.0)
        self.epsilon_min = algorithm_config.get('epsilon_min', 0.01)
        self.epsilon_decay = algorithm_config.get('epsilon_decay', 777)
        self.learning_rate = algorithm_config.get('learning_rate', 1e-4)
        self.gamma = algorithm_config.get('gamma', 0.99)
        self.tau = algorithm_config.get('tau', 0.005)
        self.batch_size = algorithm_config.get('batch_size', 32)
        
        # 训练控制
        self.training = True
        self.step_count = 0
        self.update_count = 0
        self.train_every_steps = algorithm_config.get('train_every_steps', 4)
        self.target_update_freq = algorithm_config.get('target_update_freq', 1000)

        # 通信历史
        self.communication_history = {}

    def expand_task_features(self, task_id, observation:Dict):
        """
        将任务ID展开为连续特征向量，而不是使用one-hot编码
        
        Args:
            task_id: 任务ID
            observation: 环境观测
            
        Returns:
            list: 4维连续特征向量 [pos_x_norm, pos_y_norm, priority_norm, remaining_norm]
        """
        if task_id is None or task_id < 0:
            return [0.0, 0.0, 0.0, 0.0]

        # 转换 task_info -> dict {id: task}
        task_info = observation['task_info']
        task = next((t for t in task_info if t['id'] == task_id), None)
        if task is None:
            return [0.0, 0.0, 0.0, 0.0]

        # 任务属性提取与归一化
        task_pos = task['position']
        pos_x_norm = task_pos[0] / self.config.MAP_SIZE[0]  # x坐标归一化
        pos_y_norm = task_pos[1] / self.config.MAP_SIZE[1]  # y坐标归一化
        remaining_norm = (task['data_size'] - 200.0) / 200.0  # 剩余数据量归一化 (范围200-400MB)
        priority_norm = task['priority'] / 5.0  # 优先级归一化 (范围1-5)

        return [pos_x_norm, pos_y_norm, priority_norm, remaining_norm]
    
    def build_neighbor_pooled_feature(self, communication_datas, observation: Dict):
        """
        将某个邻居 sender_id 的最近 H 条通信记录压缩为固定长度特征。
        每条记录只包含：
            - last_action_task -> expand_task_features -> [task_pos_x, task_pos_y, priority, remaining] (4)
            - sender position -> [pos_x, pos_y] (2)
        对这 6 维做 last + mean 池化，返回 2 * 6 = 12 维 numpy array。
        """
        # 如果为空，返回全零
        # if not communication_datas:
        #     return np.zeros(12, dtype=np.float32)
        
        f = 6  # 每条记录展成6维：task(4) + sender_pos(2)
        arr = np.zeros((8, f), dtype=np.float32)
        
        for t_idx in range(8):
            it = communication_datas[t_idx]
            
            # 1) 获取发送方位置
            pos = it['position']
            pos_x = float(pos[0]) / self.config.MAP_SIZE[0]
            pos_y = float(pos[1]) / self.config.MAP_SIZE[1]

            # 2) 获取任务 id（兼容命名）
            task_id = it['last_action_task']
            task_feats = self.expand_task_features(task_id, observation)  # 返回 4 维
            
            # 将task_feats和位置信息合并
            combined_features = list(task_feats) + [pos_x, pos_y]
            arr[t_idx] = combined_features
        
        # 3) 池化: last / mean 
        last = arr[-1]
        mean = arr.mean(axis=0)
        
        return np.concatenate([last, mean], axis=0)  # numpy array 2 * f  

    def update_communication_history(self, communication_data: dict):
        # 从输入数据中提取sender_id
        sender_id = communication_data["sender_id"]
        
        # 定义默认记录（结构与communication_data一致）
        default_record = {
            "sender_id": sender_id,
            "step_idx": 0,
            "position": [0.0, 0.0],
            "last_action_task": -1,
            "confidence": 0.0  # 或你需要的默认值
        }
        
            
        # 1. 首次访问：用deque初始化8条默认记录，指定maxlen=8自动维护长度
        if sender_id not in self.communication_history:
            
            # 关键：用deque初始化，而非列表，确保类型匹配
            self.communication_history[sender_id] = deque(
                [default_record] * 8,  # 初始8条默认记录
                maxlen=8  # 自动截断，始终保留最后8条
            )
            
        # 2. 追加新记录（deque会自动移除最旧的记录，无需手动截断）
        self.communication_history[sender_id].append(communication_data)
        
        # 返回更新后的历史记录（供池化函数使用）
        return list(self.communication_history[sender_id])  # 如需列表格式可转换

    def get_state(self, observation: Dict, all_communication_datas: Dict[int, Dict] = None) -> np.ndarray:
        algorithm_input = []

        # UAV自身的状态
        current_pos = observation['position']
        battery = observation.get('battery', self.config.INITIAL_BATTERY)
        algorithm_input.extend([
            current_pos[0] / self.config.MAP_SIZE[0],
            current_pos[1] / self.config.MAP_SIZE[1],
            battery / self.config.INITIAL_BATTERY
        ])

        # 所有任务的状态
        for i in range(self.config.N_TASKS):
            task = observation['task_info'][i]
            task_pos = task.get('position', [0, 0])
            data_size = (task.get('data_size', 200.0) - 200.0) / 200.0
            priority = task.get('priority', 1) / 5.0
            completed = 1.0 if task.get('completed', False) else 0.0
            algorithm_input.extend([
                task_pos[0] / self.config.MAP_SIZE[0],
                task_pos[1] / self.config.MAP_SIZE[1],
                data_size, priority, completed
            ])
        
        # 通信信息: 仅在启用通信时处理
        if self.enable_communication and all_communication_datas is not None:
            for sender_id, comm_info in all_communication_datas.items():
                if sender_id == self.agent_id:  # 跳过自己
                    continue
                comm_info_history = self.update_communication_history(comm_info)
                comm_feature = self.build_neighbor_pooled_feature(comm_info_history, observation)
                algorithm_input.extend(comm_feature)

        return np.array(algorithm_input, dtype=np.float32)

    def generate_action_mask(self, env_mask: np.ndarray, all_communication_datas: Dict[int, Dict] = None) -> np.ndarray:
        """生成动作掩码，融合所有 UAV 的通信信息和环境掩码"""
        mask = np.ones(self.action_dim, dtype=np.float32)
        
        # 环境掩码
        mask = mask * env_mask
        
        if all_communication_datas is not None:
            # 聚合所有 UAV 的通信信息
            for comm_info in all_communication_datas.values():
                last_action_task = comm_info.get('last_action_task', -1)
                confidence = comm_info.get('confidence', 0.0)
                if last_action_task >= 0 and confidence >= 0.8:  # 降低置信度阈值
                    mask[last_action_task] = 0.0  # 硬掩码：高置信度时直接屏蔽
                elif last_action_task >= 0 and confidence >= 0.5:  # 中等置信度时软掩码
                    mask[last_action_task] *= (1.0 - confidence * 0.5)  # 软掩码：降低选择概率

        return mask
    
    def select_epsilon_greedy_action(self, q_values: np.ndarray, mask: np.ndarray) -> int:
        """ε-贪婪动作选择"""
        if self.training and np.random.random() < self.epsilon:
            # 随机选择有效动作
            valid_actions = np.where(mask > 0)[0]
            if len(valid_actions) > 0:
                return np.random.choice(valid_actions)
            else:
                return self.config.N_TASKS + 1  # 悬停动作
        else:
            # 贪婪选择
            masked_q_values = q_values.copy()
            masked_q_values[mask == 0] = -np.inf
            return int(np.argmax(masked_q_values))
    
    def update_epsilon(self):
        """更新探索率"""
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    # 留着吧，感觉暂时用不到
    def set_training_mode(self, training: bool):
        """
        切换训练/评估模式：
        - training=True: 网络进入训练模式（启用 dropout / noisy 等），恢复训练时的 epsilon（可配置）
        - training=False: 网络进入评估模式（关闭 dropout），将 epsilon 设置为评估值（通常很小或0）
        另外，target_network 始终置为 eval（不参与训练）。
        """
        self.training = training

        # 主网络切换 train/eval（影响 dropout / BatchNorm 等）
        if hasattr(self, 'q_network'):
            if training:
                self.q_network.train()
            else:
                self.q_network.eval()

        # target 网络始终 eval（不参与梯度更新）
        if hasattr(self, 'target_network'):
            self.target_network.eval()

        # 探索率管理（训练/评估时的 epsilon）
        if training:
            # 恢复训练阶段 epsilon（配置里可设置默认）
            self.epsilon = getattr(self.config, 'BEDDQN_EPSILON_START', getattr(self, 'epsilon', 1.0))
        else:
            # 评估时通常设为一个小值或0（可在 config 里设置 BEDDQN_EPSILON_EVAL）
            self.epsilon = getattr(self.config, 'BEDDQN_EPSILON_EVAL', 0.0)

        # 如果使用 NoisyNet，需要在训练时重置噪声；评估时可不重置以保持确定性
        if hasattr(self, 'q_network'):
            # best-effort: 若网络含 reset_noise 方法（NoisyLinear），则调用
            if hasattr(self.q_network, 'reset_noise'):
                if training:
                    self.q_network.reset_noise()
                else:
                    # eval 时也可以重置一次以减少随机性（可选）
                    try:
                        self.q_network.reset_noise()
                    except Exception:
                        pass



class DQNAgent(BaseAgent):
    """标准DQN智能体"""
    
    def __init__(self, agent_id: int, config):
        super().__init__(agent_id, config)
        
        # DQN网络
        algorithm_config = config.get_algorithm_config()
        hidden_dim = algorithm_config.get('hidden_dim', 256)
         
        self.q_network = DQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=[hidden_dim, hidden_dim//2, hidden_dim//4]
        ).to(self.device)
        
        self.target_network = DQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=[hidden_dim, hidden_dim//2, hidden_dim//4]
        ).to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # 回放缓冲区
        buffer_size = algorithm_config.get('replay_buffer_size', 100000)
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # 更新target网络
        self.soft_update_target()
    
    
    def select_action(self, observation: Dict, env_mask: np.ndarray, all_communication_datas: Dict[int, Dict] = None) -> Tuple[int, Dict]:
        """选择动作并生成通信信息（使用序列状态和通信信息）
        
        逻辑：
        1. 如果无人机正在执行任务，选择继续(N_TASKS)
        2. 如果无人机空闲，通过算法选择动作
        3. 生成下一步的通信信息，将动作转换为实际任务ID
        
        Returns:
            action: 选择的动作
            communication_info: 通信信息字典
        """
        # 关键修复：如果无人机正在执行任务，优先选择继续当前任务
        # 如果无人机已经在执行任务，就直接选择继续当前任务，不考虑其他动作
        if -1 < observation.get('current_task_id') < self.config.N_TASKS:
            # print(f"[DEBUG] UAV {self.agent_id}: 正在执行任务 {observation['current_task_id']}, 选择继续")
            action = self.config.N_TASKS  # 继续当前任务的动作
            
            # 生成通信信息
            communication_info = {
                "sender_id": self.agent_id,
                'step_idx': observation['current_step'],
                "position": observation["position"],
                "last_action_task": observation['current_task_id'],
                "confidence": 1.0
            }
            
            if self.enable_communication and all_communication_datas is not None:
                return action, communication_info
            else:
                return action

        # 以下是空闲的无人机，需要算法选择新动作
        state = self.get_state(observation, all_communication_datas)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor).cpu().numpy()[0]
        
        # 应用动作掩码
        if self.enable_communication and all_communication_datas is not None:
            mask = self.generate_action_mask(env_mask, all_communication_datas)
            action = self.select_epsilon_greedy_action(q_values, mask)
            
            # 转换动作为实际任务ID
            if action < self.config.N_TASKS:
                actual_task_id = action  # 选择的任务ID
            elif action == self.config.N_TASKS:
                actual_task_id = observation['current_task_id']
            else:
                actual_task_id = -1  # 等待

            # 生成通信信息
            communication_info = {
                "sender_id": self.agent_id,
                'step_idx': observation['current_step'],
                "position": observation["position"],
                "last_action_task": actual_task_id,
                "confidence": 1.0
            }
            
            return action, communication_info
        else:
            mask = self.generate_action_mask(env_mask)
            action = self.select_epsilon_greedy_action(q_values, mask)
            return action

    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                            next_state: np.ndarray, done: bool):
            """存储经验到通信序列回放缓冲区"""
            self.replay_buffer.store((state, action, reward, next_state, done))


    def train(self, batch_size: int = 32):
        """训练网络"""
        if not self.replay_buffer.is_ready(batch_size):
            return None
        
        # 采样批次
        batch = self.replay_buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # 目标Q值
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算损失
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 更新计数
        self.update_count += 1
        
        # 软更新target网络
        self.soft_update_target(tau=self.tau) 
        
        # 更新epsilon
        self.update_epsilon()
        
        # 返回训练信息
        return {'loss': loss.item()}

    def store_experience_and_train(self, experience):
        """
        experience: tuple
            - 无通信: (state, action, reward, next_state, done, None, None)
            - 有通信: (state, action, reward, next_state, done, current_comm_i, previous_comms)
        """
        state, action, reward, next_state, done = experience
        self.store_experience(state, action, reward, next_state, done)

        # 训练
        return self.train(self.batch_size)

    def reset_episode(self):
        """重置episode状态"""
        # DQN不需要重置隐藏状态，但保持接口一致性
        self.communication_history.clear()
    
    def soft_update_target(self, tau: float = 0.005):
        """软更新目标网络"""
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
    
    def save_model(self, filepath: str):
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, filepath)
    
    def load_model(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']


class DDQNAgent(BaseAgent):
    """Double DQN智能体"""
    
    def __init__(self, agent_id: int, config):
        super().__init__(agent_id, config)
        algorithm_config = config.get_algorithm_config('DDQN')
        hidden_dim = algorithm_config.get('hidden_dim', 256)
        
        self.q_network = DQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=[hidden_dim//2, hidden_dim, hidden_dim//2]
        ).to(self.device)

        self.target_network = DQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=[hidden_dim//2, hidden_dim, hidden_dim//2]
        ).to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # 学习率调度器
        self.lr_scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1000,  # 每1000次更新降低学习率
            gamma=0.9        # 学习率衰减因子
        )
        
        # 回放缓冲区（使用优先经验回放）
        buffer_size = algorithm_config.get('replay_buffer_size', 100000)
        # self.replay_buffer = ReplayBuffer(buffer_size)
        self.replay_buffer = PrioritizedReplayBuffer(
            buffer_size,
            alpha=algorithm_config.get('per_alpha', 0.6),
            beta_start=algorithm_config.get('per_beta_start', 0.4),
            beta_end=algorithm_config.get('per_beta_end', 1.0),
            beta_anneal_steps=algorithm_config.get('per_beta_anneal_steps', 100000)
        )

        # **关键：初始化时把 online 参数完整 copy 给 target**
        self.target_network.load_state_dict(self.q_network.state_dict())

        # counters
        self.update_count = 0
        self.step_count = 0
    
    def select_action(self, observation: Dict, env_mask: np.ndarray, all_communication_datas: Dict[int, Dict] = None) -> Tuple[int, Dict]:
        """选择动作"""
        # 关键修复：如果无人机正在执行任务，优先选择继续当前任务
        # 如果无人机已经在执行任务，就直接选择继续当前任务，不考虑其他动作
        if -1 < observation.get('current_task_id') < self.config.N_TASKS:
            # print(f"[DEBUG] UAV {self.agent_id}: 正在执行任务 {observation['current_task_id']}, 选择继续")
            action = self.config.N_TASKS  # 继续当前任务的动作
            
            # 生成通信信息
            communication_info = {
                "sender_id": self.agent_id,
                'step_idx': observation['current_step'],
                "position": observation["position"],
                "last_action_task": observation['current_task_id'],
                "confidence": 1.0
            }
            
            if self.enable_communication and all_communication_datas is not None:
                return action, communication_info
            else:
                return action

        # 以下是空闲的无人机，需要算法选择新动作
        state = self.get_state(observation, all_communication_datas)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor).cpu().numpy()[0]
        
        # 应用动作掩码
        if self.enable_communication and all_communication_datas is not None:
            mask = self.generate_action_mask(env_mask, all_communication_datas)
            action = self.select_epsilon_greedy_action(q_values, mask)
            
            # 转换动作为实际任务ID
            if action < self.config.N_TASKS:
                actual_task_id = action  # 选择的任务ID
            elif action == self.config.N_TASKS:
                actual_task_id = observation['current_task_id']
            else:
                actual_task_id = -1  # 等待

            # 生成通信信息
            communication_info = {
                "sender_id": self.agent_id,
                'step_idx': observation['current_step'],
                "position": observation["position"],
                "last_action_task": actual_task_id,
                "confidence": 1.0
            }
            
            return action, communication_info
        else:
            mask = self.generate_action_mask(env_mask)
            action = self.select_epsilon_greedy_action(q_values, mask)
            return action
     
    # def store_experience(self, state: np.ndarray, action: int, reward: float, 
    #                     next_state: np.ndarray, done: bool):
    #     """存储经验到经验回放缓冲区"""
    #     self.replay_buffer.store((state, action, reward, next_state, done))

    # def train(self, batch_size: int = 32):
    #     """训练网络（适配普通ReplayBuffer：删除PER的indices/is_weights/优先级更新）"""
    #     # 1. 检查Buffer是否满足训练条件（不变）
    #     if self.replay_buffer.size() < batch_size:
    #         return None
        
    #     # 2. 普通Buffer采样：仅返回batch，无indices和is_weights（核心修改）
    #     # 原代码：batch, indices, is_weights = self.replay_buffer.sample(batch_size)
    #     batch = self.replay_buffer.sample(batch_size)  # 普通Buffer仅返回经验元组
    #     states, actions, rewards, next_states, dones = zip(*batch)
        
    #     # 3. 数据类型转换（仅删除is_weights的转换，其他不变）
    #     states = torch.FloatTensor(np.array(states)).to(self.device)
    #     actions = torch.LongTensor(actions).to(self.device)
    #     rewards = torch.FloatTensor(rewards).to(self.device)
    #     next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
    #     dones = torch.FloatTensor(dones).to(self.device)
    #     # 原代码：is_weights = torch.FloatTensor(is_weights).to(self.device)  # 删除PER的is_weights
        
    #     # 4. 当前Q值计算（不变）
    #     current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
    #     # 5. Double DQN目标Q值计算（不变）
    #     with torch.no_grad():
    #         next_actions = self.q_network(next_states).argmax(dim=1)
    #         next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
    #         target_q_values = rewards + (self.gamma * next_q_values * (1.0 - dones))
        
    #     # 6. Loss计算：删除PER的is_weights加权（核心修改）
    #     # 原代码：loss_per_sample = F.smooth_l1_loss(current_q_values, target_q_values, reduction='none')
    #     #        weighted_loss = (is_weights * loss_per_sample).mean()
    #     loss = F.smooth_l1_loss(current_q_values, target_q_values, reduction='mean')  # 普通Buffer直接计算均值
        
    #     # 7. 反向传播（不变）
    #     self.optimizer.zero_grad()
    #     loss.backward()
    #     grad_clip = self.config.get_algorithm_config().get('grad_clip', 10.0)
    #     torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=grad_clip)
    #     self.optimizer.step()
        
    #     # 8. 删除PER的“优先级更新”步骤（核心修改）
    #     # 原代码：self.replay_buffer.update_priorities(indices, abs_errors)  # PER特有，普通Buffer无需
        
    #     # 9. 后续更新逻辑（学习率、target网络、epsilon，不变）
    #     self.update_count += 1
    #     if self.update_count % 100 == 0:
    #         self.lr_scheduler.step()
    #     self.soft_update_target(tau=self.tau)
    #     self.update_epsilon()
        
    #     # 返回训练信息（仅返回普通loss，无PER相关指标）
    #     return {'loss': float(loss.detach().cpu().item())}
    
    # def store_experience_and_train(self, experience):
        """经验存储+训练（适配普通Buffer：无PER相关参数）"""
        # experience tuple：(state, action, reward, next_state, done)（无td_error）
        state, action, reward, next_state, done = experience
        self.store_experience(state, action, reward, next_state, done)  # 仅传递五要素
        
        return self.train(self.batch_size)

    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool, td_error: Optional[float] = None):
        """存储经验到优先经验回放缓冲区"""
        self.replay_buffer.store((state, action, reward, next_state, done), td_error)

    def train(self, batch_size: int = 32):
        """训练网络（Double DQN + PER + Huber + grad clip）"""
        if self.replay_buffer.size() < batch_size:
            return None
        
        # 采样批次
        batch, indices, is_weights = self.replay_buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        is_weights = torch.FloatTensor(is_weights).to(self.device)
        
        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Double DQN目标Q值计算
        with torch.no_grad():
            # 使用主网络选择动作
            next_actions = self.q_network(next_states).argmax(dim=1)
            # 使用目标网络评估Q值
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q_values = rewards + (self.gamma * next_q_values * (1.0 - dones))
        
        # TD error (用于 PER)
        td_errors = (target_q_values - current_q_values).detach().cpu().numpy()
        abs_errors = np.abs(td_errors) + 1e-6

        # per-sample Huber loss
        loss_per_sample = F.smooth_l1_loss(current_q_values, target_q_values, reduction='none')  # (B,)
        weighted_loss = (is_weights * loss_per_sample).mean()
        
        # 反向传播
        self.optimizer.zero_grad()
        weighted_loss.backward()
        algorithm_config = self.config.get_algorithm_config()
        grad_clip = algorithm_config.get('grad_clip', 10.0)
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=grad_clip)
        self.optimizer.step()
        
        # 更新 PER 优先级 (用 abs TD error)
        self.replay_buffer.update_priorities(indices, abs_errors)
        
        # 更新计数
        self.update_count += 1
        
        # 学习率调度
        if self.update_count % 100 == 0:
            self.lr_scheduler.step()
        
        # 软更新target网络
        self.soft_update_target(tau=self.tau) 
        
        # 更新epsilon
        self.update_epsilon()
        
        # 返回训练信息
        return {'loss': float(weighted_loss.detach().cpu().item())}
    
    def store_experience_and_train(self, experience):
        """
        experience: tuple
            - 无通信: (state, action, reward, next_state, done, None, None)
            - 有通信: (state, action, reward, next_state, done, current_comm_i, previous_comms)
        """
        state, action, reward, next_state, done = experience
        self.store_experience(state, action, reward, next_state, done)

        # 训练
        return self.train(self.batch_size)

    def reset_episode(self):
        """重置当前episode"""
        self.communication_history.clear()

    def soft_update_target(self, tau: float = 0.005):
        """软更新目标网络"""
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)
    
    def save_model(self, filepath: str):
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, filepath)
    
    def load_model(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']


class DRQNAgent(BaseAgent):
    """Deep Recurrent Q-Network智能体"""
    
    def __init__(self, agent_id: int, config):
        super().__init__(agent_id, config)
        
        # DRQN网络
        algorithm_config = config.get_algorithm_config()
        hidden_dim = algorithm_config.get('hidden_dim', 256)
        gru_hidden = algorithm_config.get('gru_hidden', 128)
        
        self.q_network = EnhancedDRQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            gru_hidden=gru_hidden
        ).to(self.device)
        
        self.target_network = EnhancedDRQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            gru_hidden=gru_hidden
        ).to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # 学习率调度器
        self.lr_scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1000,  # 每1000次更新降低学习率
            gamma=0.9        # 学习率衰减因子
        )
        
        # 序列相关参数
        self.sequence_length = algorithm_config.get('sequence_length', 8)
        self.hidden_state = None
        self.target_hidden_state = None
        self.state_sequence = []
        
        # 序列回放缓冲区
        buffer_size = algorithm_config.get('replay_buffer_size', 100000)
        self.replay_buffer = SequentialReplayBuffer(buffer_size, self.sequence_length)
        
        # 更新target网络
        self.update_target_network()
    
    def select_action(self, observation: Dict, all_communication_datas: Dict[int, Dict], env_mask: np.ndarray = None) -> int:
        """选择动作（使用序列状态）"""
        state = self.get_state(observation, all_communication_datas)
        
        # 更新状态序列
        self.state_sequence.append(state)
        if len(self.state_sequence) > self.sequence_length:
            self.state_sequence.pop(0)
        
        # 准备序列输入
        if len(self.state_sequence) < self.sequence_length:
            # 填充序列
            padded_sequence = [np.zeros_like(state)] * (self.sequence_length - len(self.state_sequence))
            padded_sequence.extend(self.state_sequence)
        else:
            padded_sequence = self.state_sequence[-self.sequence_length:]
        
        with torch.no_grad():
            sequence_tensor = torch.FloatTensor(padded_sequence).unsqueeze(0).to(self.device)
            q_values, self.hidden_state = self.q_network(sequence_tensor, self.hidden_state)
            q_values = q_values.cpu().numpy()[0]
        
        # 应用动作掩码
        mask = self.generate_action_mask(all_communication_datas, env_mask)
        
        # ε-贪婪选择
        action = self.select_epsilon_greedy_action(q_values, mask)
        
        # 自身通信信息
        communication_info = {
            "sender_id": self.agent_id,
            "position": observation["position"],
            "last_action_task": action if action < self.config.N_TASKS else -1,
            "confidence": 1.0
        }

        return action, communication_info
    
    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """存储经验到序列回放缓冲区"""
        self.replay_buffer.store(state, action, reward, next_state, done)
        
        if done:
            self.replay_buffer.end_episode()
    
    def train(self, batch_size: int = 32):
        """训练网络（序列批次）"""
        if self.replay_buffer.size() < batch_size:
            return None
        
        # 采样序列批次
        sequences = self.replay_buffer.sample_sequences(batch_size)
        
        states_batch = []
        actions_batch = []
        rewards_batch = []
        next_states_batch = []
        dones_batch = []
        
        for sequence in sequences:
            seq_states, seq_actions, seq_rewards, seq_next_states, seq_dones = zip(*sequence)
            states_batch.append(seq_states)
            actions_batch.append(seq_actions)
            rewards_batch.append(seq_rewards)
            next_states_batch.append(seq_next_states)
            dones_batch.append(seq_dones)
        
        states = torch.FloatTensor(states_batch).to(self.device)
        actions = torch.LongTensor(actions_batch).to(self.device)
        rewards = torch.FloatTensor(rewards_batch).to(self.device)
        next_states = torch.FloatTensor(next_states_batch).to(self.device)
        dones = torch.BoolTensor(dones_batch).to(self.device)
        
        # 前向传播
        q_values, _ = self.q_network(states)
        current_q_values = q_values.gather(2, actions.unsqueeze(2)).squeeze(2)
        
        # 目标Q值计算
        with torch.no_grad():
            next_q_values, _ = self.target_network(next_states)
            max_next_q_values = next_q_values.max(2)[0]
            target_q_values = rewards + (self.gamma * max_next_q_values * ~dones)
        
        # 计算损失
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # 更新计数
        self.update_count += 1
        
        # 学习率调度
        if self.update_count % 100 == 0:
            self.lr_scheduler.step()
        
        # 更新target网络
        if self.update_count % self.target_update_freq == 0:
            self.update_target_network()
        
        # 更新epsilon
        self.update_epsilon()
        
        # 返回训练信息
        return {'loss': loss.item()}
    
    def reset_episode(self):
        """重置episode状态"""
        self.hidden_state = None
        self.target_hidden_state = None
        self.state_sequence = []
    
    def update_target_network(self):
        """更新目标网络"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def save_model(self, filepath: str):
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, filepath)
    
    def load_model(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']


class DDRQNAgent(BaseAgent):
    """Double Deep Recurrent Q-Network智能体（支持通信）"""
    
    def __init__(self, agent_id: int, config):
        super().__init__(agent_id, config)
        
        # DDRQN网络 - 使用DDRQN专用配置
        algorithm_config = config.get_algorithm_config()
        hidden_dim = algorithm_config.get('hidden_dim', 256)
        gru_hidden = algorithm_config.get('gru_hidden', 128)
        
        self.q_network = EnhancedDRQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            gru_hidden=gru_hidden
        ).to(self.device)
        
        self.target_network = EnhancedDRQNNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            gru_hidden=gru_hidden
        ).to(self.device)
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # 序列相关参数
        self.sequence_length = algorithm_config.get('sequence_length', 8)
        self.hidden_state = None
        self.target_hidden_state = None
        self.state_sequence = []
        
        # 通信序列回放缓冲区
        buffer_size = algorithm_config.get('replay_buffer_size', 100000)
        self.replay_buffer = CommunicationSequentialBuffer(buffer_size, self.sequence_length)
        
        # 更新target网络
        self.update_target_network()
    
    def select_action(self, observation: Dict, env_mask: np.ndarray, all_communication_datas: Dict[int, Dict] = None) -> Tuple[int, Dict]:
        """选择动作并生成通信信息（使用序列状态和通信信息）
        
        逻辑：
        1. 如果无人机正在执行任务，选择继续(N_TASKS)
        2. 如果无人机空闲，通过算法选择动作
        3. 生成下一步的通信信息，将动作转换为实际任务ID
        
        Returns:
            action: 选择的动作
            communication_info: 通信信息字典
        """
        
        # 关键修复：如果无人机正在执行任务，优先选择继续当前任务
        # 如果无人机已经在执行任务，就直接选择继续当前任务，不考虑其他动作
        if -1 < observation.get('current_task_id') < self.config.N_TASKS:
            # print(f"[DEBUG] UAV {self.agent_id}: 正在执行任务 {observation['current_task_id']}, 选择继续")
            action = self.config.N_TASKS  # 继续当前任务的动作
            
            # 生成通信信息
            communication_info = {
                "sender_id": self.agent_id,
                'step_idx': observation['current_step'],
                "position": observation["position"],
                "last_action_task": observation['current_task_id'],
                "confidence": 1.0
            }
            
            if self.enable_communication and all_communication_datas is not None:
                return action, communication_info
            else:
                return action
        
        # 以下是空闲的无人机，需要算法选择新动作
        state = self.get_state(observation, all_communication_datas)
        communication_info = {}
        
        # 更新状态序列
        self.state_sequence.append(state)
        if len(self.state_sequence) > self.sequence_length:
            self.state_sequence.pop(0)
        
        # 准备序列输入
        if len(self.state_sequence) < self.sequence_length:
            # 填充序列
            padded_sequence = [np.zeros_like(state)] * (self.sequence_length - len(self.state_sequence))
            padded_sequence.extend(self.state_sequence)
        else:
            padded_sequence = self.state_sequence[-self.sequence_length:]
        
        # --- 替换为（修复版） ---
        with torch.no_grad():
            # sequence_tensor: [1, seq_len, state_dim]
            sequence_tensor = torch.FloatTensor(padded_sequence).unsqueeze(0).to(self.device)
            q_vals_tensor, self.hidden_state = self.q_network(sequence_tensor, self.hidden_state)
            # q_vals_tensor: tensor shape either [1, seq_len, action_dim] or [seq_len, action_dim] depending on net
            q_vals_np = q_vals_tensor.cpu().numpy()
            # normalize shape to [seq_len, action_dim]
            if q_vals_np.ndim == 3:
                q_vals_np = q_vals_np[0]
            # Select the Q-values at the last timestep for making current action
            q_values = q_vals_np[-1]   # shape -> (action_dim,)
            # ensure mask is numpy array (1D)
            if not isinstance(env_mask, np.ndarray):
                env_mask = np.asarray(env_mask)
        
        # print(f"[DEBUG] UAV {self.agent_id}: 无当前任务，通过算法选择动作")
        
        # 有通信信息
        if self.enable_communication and all_communication_datas is not None:
            mask = self.generate_action_mask(env_mask, all_communication_datas)
            # ε-贪婪选择
            action = self.select_epsilon_greedy_action(q_values, mask)
                    
            # 转换动作为实际任务ID
            if action < self.config.N_TASKS:
                actual_task_id = action  # 选择的任务ID
            elif action == self.config.N_TASKS:
                actual_task_id = observation['current_task_id']
            else:
                actual_task_id = -1  # 等待

            # 生成通信信息
            communication_info = {
                "sender_id": self.agent_id,
                'step_idx': observation['current_step'],
                "position": observation["position"],
                "last_action_task": actual_task_id,
                "confidence": 1.0
            }
            
            return action, communication_info
        # 没有通信信息
        else:
            mask = self.generate_action_mask(env_mask)
            action = self.select_epsilon_greedy_action(q_values, mask)
            return action

    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """存储经验到通信序列回放缓冲区"""
        self.replay_buffer.store((state, action, reward, next_state, done))

        if done:
            self.replay_buffer.end_episode()
    
    def train(self, batch_size: int = 32):
        """训练网络（Double DQN + 序列批次）"""
        if self.replay_buffer.size() < batch_size:
            return None
        
        # 采样序列批次
        sequences = self.replay_buffer.sample_sequences(batch_size)
        
        # 检查是否有有效序列
        if not sequences or len(sequences) == 0:
            return None
        
        states_batch = []
        actions_batch = []
        rewards_batch = []
        next_states_batch = []
        dones_batch = []
        
        for sequence in sequences:
            seq_states, seq_actions, seq_rewards, seq_next_states, seq_dones = zip(*sequence)

            states_batch.append(seq_states)
            actions_batch.append(seq_actions)
            rewards_batch.append(seq_rewards)
            next_states_batch.append(seq_next_states)
            dones_batch.append(seq_dones)
        
        states = torch.FloatTensor(states_batch).to(self.device)
        actions = torch.LongTensor(actions_batch).to(self.device)
        rewards = torch.FloatTensor(rewards_batch).to(self.device)
        next_states = torch.FloatTensor(next_states_batch).to(self.device)
        dones = torch.BoolTensor(dones_batch).to(self.device)
        
        # 前向传播
        q_values, _ = self.q_network(states)
        current_q_values = q_values.gather(2, actions.unsqueeze(2)).squeeze(2)
        
        # Double DQN目标Q值计算
        with torch.no_grad():
            # 使用主网络选择动作
            next_q_main, _ = self.q_network(next_states)
            next_actions = next_q_main.argmax(2)
            
            # 使用目标网络评估Q值
            next_q_target, _ = self.target_network(next_states)
            next_q_values = next_q_target.gather(2, next_actions.unsqueeze(2)).squeeze(2)
            
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 计算损失
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # 更新计数
        self.update_count += 1
        
        # 更新target网络
        if self.update_count % self.target_update_freq == 0:
            self.update_target_network()
        
        # 更新epsilon
        self.update_epsilon()
        
        return {'loss': loss.item()}
    
    def store_experience_and_train(self, experience):
        """
        experience: tuple
            - 无通信: (state, action, reward, next_state, done, None, None)
            - 有通信: (state, action, reward, next_state, done, current_comm_i, previous_comms)
        """
        state, action, reward, next_state, done = experience
        self.store_experience(state, action, reward, next_state, done)

        # 训练
        return self.train(self.batch_size)

    def reset_episode(self):
        """重置episode状态"""
        self.hidden_state = None
        self.target_hidden_state = None
        self.state_sequence = []
        self.communication_history.clear()
    
    def update_target_network(self):
        """软更新目标网络"""
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
    
    def save_model(self, filepath: str):
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, filepath)
    
    def load_model(self, filepath: str):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']
