#!/usr/bin/env python3
"""
@Time    : 2025/1/15 10:00
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : prioritized_replay_buffer.py
@Description: 优先经验回放缓冲区 (PER) 实现
"""

import random
import numpy as np
from collections import deque
from typing import List, Tuple, Optional


class SumTree:
    """Sum Tree数据结构，用于高效的优先级采样"""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0
    
    def _propagate(self, idx: int, change: float):
        """向上传播优先级变化"""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)
    
    def _retrieve(self, idx: int, s: float) -> int:
        """检索叶节点索引"""
        left = 2 * idx + 1
        right = left + 1
        
        if left >= len(self.tree):
            return idx
        
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])
    
    def total(self) -> float:
        """返回总优先级"""
        return self.tree[0]
    
    def add(self, priority: float, data):
        """添加新数据"""
        idx = self.write + self.capacity - 1
        
        self.data[self.write] = data
        self.update(idx, priority)
        
        self.write += 1
        if self.write >= self.capacity:
            self.write = 0
        
        if self.n_entries < self.capacity:
            self.n_entries += 1
    
    def update(self, idx: int, priority: float):
        """更新优先级"""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)
    
    def get(self, s: float) -> Tuple[int, float, object]:
        """根据优先级获取数据"""
        idx = self._retrieve(0, s)
        dataIdx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[dataIdx]


class PrioritizedReplayBuffer:
    """优先经验回放缓冲区"""
    
    def __init__(self, capacity: int, alpha: float = 0.6, beta_start: float = 0.4, beta_end: float = 1.0, beta_anneal_steps: int = 100000):
        """
        Args:
            capacity: 缓冲区容量
            alpha: 优先级指数 (0=uniform, 1=full prioritization)
            beta_start: 重要性采样权重起始值
            beta_end: 重要性采样权重结束值
            beta_anneal_steps: beta退火步数
        """
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_steps = beta_anneal_steps
        self.frame = 1
        
        # 最小优先级，避免某些经验永远不被采样
        self.epsilon = 0.01
        self.max_priority = 1.0
    
    def _get_priority(self, error: float) -> float:
        """计算优先级"""
        return (np.abs(error) + self.epsilon) ** self.alpha
    
    def store(self, experience: Tuple, error: Optional[float] = None):
        """存储经验"""
        if error is None:
            priority = self.max_priority
        else:
            priority = self._get_priority(error)
        
        self.tree.add(priority, experience)
        
        # 更新最大优先级
        if priority > self.max_priority:
            self.max_priority = priority
    
    def sample(self, batch_size: int) -> Tuple[List[Tuple], np.ndarray, np.ndarray]:
        """采样批次
        
        Returns:
            batch: 经验批次
            indices: 采样索引
            is_weights: 重要性采样权重
        """
        batch = []
        indices = []
        priorities = []
        
        # 计算当前beta值
        beta = self.beta_start + (self.beta_end - self.beta_start) * min(1.0, self.frame / self.beta_anneal_steps)
        
        segment = self.tree.total() / batch_size
        
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            idx, priority, data = self.tree.get(s)
            
            batch.append(data)
            indices.append(idx)
            priorities.append(priority)
        
        # 计算重要性采样权重
        sampling_probabilities = np.array(priorities) / self.tree.total()
        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -beta)
        is_weights /= is_weights.max()  # 归一化
        
        self.frame += 1
        
        return batch, np.array(indices), is_weights
    
    def update_priorities(self, indices: np.ndarray, errors: np.ndarray):
        """更新优先级"""
        for idx, error in zip(indices, errors):
            priority = self._get_priority(error)
            self.tree.update(idx, priority)
            
            # 更新最大优先级
            if priority > self.max_priority:
                self.max_priority = priority
    
    def size(self) -> int:
        """返回缓冲区大小"""
        return self.tree.n_entries
    
    def __len__(self):
        return self.size()

    def clear(self):
        """清空缓冲区"""
        self.tree = SumTree(self.capacity)
        self.frame = 1
        self.max_priority = 1.0


class PrioritizedSequentialReplayBuffer:
    """支持序列训练的优先经验回放缓冲区"""
    
    def __init__(self, capacity: int, sequence_length: int, alpha: float = 0.6, beta_start: float = 0.4, beta_end: float = 1.0, beta_anneal_steps: int = 100000):
        self.capacity = capacity
        self.sequence_length = sequence_length
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_steps = beta_anneal_steps
        self.frame = 1
        
        # 存储完整episodes
        self.episodes = deque(maxlen=capacity // sequence_length)
        self.current_episode = []
        
        # 优先级存储
        self.episode_priorities = deque(maxlen=capacity // sequence_length)
        self.epsilon = 0.01
        self.max_priority = 1.0
    
    def store(self, experience: Tuple):
        """存储单步经验"""
        self.current_episode.append(experience)
    
    def end_episode(self, episode_error: Optional[float] = None):
        """结束episode并存储"""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode.copy())
            
            # 计算episode优先级
            if episode_error is None:
                priority = self.max_priority
            else:
                priority = (np.abs(episode_error) + self.epsilon) ** self.alpha
            
            self.episode_priorities.append(priority)
            
            if priority > self.max_priority:
                self.max_priority = priority
            
            self.current_episode = []
    
    def sample_sequences(self, batch_size: int) -> Tuple[List[List[Tuple]], np.ndarray, np.ndarray]:
        """采样序列批次"""
        if len(self.episodes) == 0:
            return [], np.array([]), np.array([])
        
        # 计算当前beta值
        beta = self.beta_start + (self.beta_end - self.beta_start) * min(1.0, self.frame / self.beta_anneal_steps)
        
        # 归一化优先级
        priorities = np.array(self.episode_priorities)
        probabilities = priorities / priorities.sum()
        
        # 采样episode索引
        indices = np.random.choice(len(self.episodes), size=batch_size, p=probabilities)
        
        sequences = []
        for idx in indices:
            episode = self.episodes[idx]
            
            if len(episode) <= self.sequence_length:
                sequences.append(episode)
            else:
                # 随机选择子序列
                start_idx = random.randint(0, len(episode) - self.sequence_length)
                sequence = episode[start_idx:start_idx + self.sequence_length]
                sequences.append(sequence)
        
        # 计算重要性采样权重
        sampling_probabilities = probabilities[indices]
        is_weights = np.power(len(self.episodes) * sampling_probabilities, -beta)
        is_weights /= is_weights.max()
        
        self.frame += 1
        
        return sequences, indices, is_weights
    
    def update_priorities(self, indices: np.ndarray, errors: np.ndarray):
        """更新episode优先级"""
        for idx, error in zip(indices, errors):
            priority = (np.abs(error) + self.epsilon) ** self.alpha
            
            if idx < len(self.episode_priorities):
                self.episode_priorities[idx] = priority
                
                if priority > self.max_priority:
                    self.max_priority = priority
    
    def size(self) -> int:
        """返回存储的总经验数量"""
        total_experiences = sum(len(episode) for episode in self.episodes)
        total_experiences += len(self.current_episode)
        return total_experiences
    
    def clear(self):
        """清空缓冲区"""
        self.episodes.clear()
        self.current_episode.clear()
        self.episode_priorities.clear()
        self.frame = 1
        self.max_priority = 1.0