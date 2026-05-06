#!/usr/bin/env python3
"""
@Time    : 2025/1/15 10:00
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : replay_buffer.py
@Description: 标准经验回放缓冲区实现，用于DQN和DDQN算法
"""

import random
import numpy as np
from collections import deque
from typing import List, Tuple, Optional


class ReplayBuffer:
    """标准经验回放缓冲区"""
    
    def __init__(self, capacity: int):
        """
        Args:
            capacity: 缓冲区容量
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def __len__(self):
        return self.size()

    def store(self, experience: Tuple):
        """存储单步经验（包含通信信息）
        
        Args:
            experience: (state, action, reward, next_state, done)
        """
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """随机采样批次
        
        Args:
            batch_size: 批次大小
            
        Returns:
            batch: 经验批次
        """
        return random.sample(self.buffer, batch_size)
    
    def size(self) -> int:
        """返回缓冲区大小"""
        return len(self.buffer)
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的经验进行采样"""
        return len(self.buffer) >= batch_size


class SMDPReplayBuffer:
    """SMDP经验回放缓冲区 - 支持存储持续时间信息"""
    
    def __init__(self, capacity: int):
        """
        Args:
            capacity: 缓冲区容量
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def __len__(self):
        return self.size()

    def store(self, experience: Tuple):
        """存储SMDP经验
        
        Args:
            experience: (state, action, reward, next_state, done, duration)
                       或 (state, action, reward, next_state, done) - 兼容标准格式
        """
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """随机采样批次
        
        Args:
            batch_size: 批次大小
            
        Returns:
            batch: 经验批次
        """
        return random.sample(self.buffer, batch_size)
    
    def size(self) -> int:
        """返回缓冲区大小"""
        return len(self.buffer)
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的经验进行采样"""
        return len(self.buffer) >= batch_size


class CommunicationReplayBuffer:
    """经验回放：支持存 tuple 也支持展开参数，且可存 current_comm 与 previous_comms"""
    
    def __init__(self, capacity: int):
        """
        Args:
            capacity: 缓冲区容量
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def store(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """
        统一以 7 元组存储：(state, action, reward, next_state, done, current_comm, previous_comms)
        """
        return self.buffer.append(state, action, reward, next_state, done)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """随机采样批次
        
        Args:
            batch_size: 批次大小
            
        Returns:
            batch: 经验批次
        """
        return random.sample(self.buffer, batch_size)
    
    def size(self) -> int:
        """返回缓冲区大小"""
        return len(self.buffer)
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的经验进行采样"""
        return len(self.buffer) >= batch_size


class NStepReplayBuffer:
    """支持N-step学习的经验回放缓冲区"""
    
    def __init__(self, capacity: int, n_step: int = 3, gamma: float = 0.99):
        """
        Args:
            capacity: 缓冲区容量
            n_step: N-step返回的步数
            gamma: 折扣因子
        """
        self.buffer = deque(maxlen=capacity)
        self.n_step_buffer = deque(maxlen=n_step)
        self.capacity = capacity
        self.n_step = n_step
        self.gamma = gamma
    
    def _get_n_step_info(self) -> Tuple[float, np.ndarray, bool]:
        """计算N-step返回"""
        reward = 0.0
        next_state = self.n_step_buffer[-1][3]  # 最后一个next_state
        done = self.n_step_buffer[-1][4]  # 最后一个done
        
        # 计算累积奖励
        for i, (_, _, r, _, d) in enumerate(self.n_step_buffer):
            reward += (self.gamma ** i) * r
            if d:  # 如果episode结束，提前停止
                next_state = self.n_step_buffer[i][3]
                done = d
                break
        
        return reward, next_state, done
    
    def store(self, experience: Tuple):
        """存储经验
        
        Args:
            experience: (state, action, reward, next_state, done)
        """
        self.n_step_buffer.append(experience)
        
        if len(self.n_step_buffer) == self.n_step:
            # 获取N-step信息
            n_step_reward, n_step_next_state, n_step_done = self._get_n_step_info()
            
            # 构建N-step经验
            state, action = self.n_step_buffer[0][:2]
            n_step_experience = (state, action, n_step_reward, n_step_next_state, n_step_done)
            
            self.buffer.append(n_step_experience)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """随机采样批次"""
        return random.sample(self.buffer, batch_size)
    
    def size(self) -> int:
        """返回缓冲区大小"""
        return len(self.buffer)
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()
        self.n_step_buffer.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的经验进行采样"""
        return len(self.buffer) >= batch_size