#!/usr/bin/env python3
"""
@Time    : 2025/1/15 10:00
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : sequential_buffer.py
@Description: 序列回放缓冲区实现，用于DRQN和DDRQN算法
"""

import random
import numpy as np
from collections import deque
from typing import List, Tuple, Optional


class SequentialReplayBuffer:
    """序列回放缓冲区，用于DRQN算法"""
    
    def __init__(self, capacity: int, sequence_length: int):
        """
        Args:
            capacity: 缓冲区容量（以episode为单位）
            sequence_length: 序列长度
        """
        self.episodes = deque(maxlen=capacity)
        self.current_episode = []
        self.sequence_length = sequence_length
        self.capacity = capacity
    
    def store(self, experience: Tuple):
        """存储单步经验
        
        Args:
            experience: (state, action, reward, next_state, done, hidden_state)
        """
        self.current_episode.append(experience)
    
    def end_episode(self):
        """结束当前episode并存储"""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode.copy())
            self.current_episode = []
    
    def sample_sequences(self, batch_size: int) -> List[List[Tuple]]:
        """采样序列批次
        
        Args:
            batch_size: 批次大小
            
        Returns:
            sequences: 序列批次
        """
        if len(self.episodes) == 0:
            return []
        
        sequences = []
        for _ in range(batch_size):
            # 随机选择一个episode
            episode = random.choice(self.episodes)
            
            if len(episode) <= self.sequence_length:
                # 如果episode长度不足，使用整个episode
                sequences.append(episode)
            else:
                # 随机选择一个起始位置
                start_idx = random.randint(0, len(episode) - self.sequence_length)
                sequence = episode[start_idx:start_idx + self.sequence_length]
                sequences.append(sequence)
        
        return sequences
    
    def size(self) -> int:
        """返回存储的总经验数量"""
        total_experiences = sum(len(episode) for episode in self.episodes)
        total_experiences += len(self.current_episode)
        return total_experiences
    
    def episode_count(self) -> int:
        """返回存储的episode数量"""
        return len(self.episodes)
    
    def clear(self):
        """清空缓冲区"""
        self.episodes.clear()
        self.current_episode.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的episode进行采样"""
        return len(self.episodes) >= batch_size


class CommunicationSequentialBuffer:
    """支持通信信息的序列回放缓冲区，用于DDRQN算法"""
    """
    每 step 存 (state, action, reward, next_state, done, current_comm, previous_comms)
    episodes: list of episodes, each episode is list of such tuples
    """
    
    def __init__(self, capacity: int, sequence_length: int):
        """
        Args:
            capacity: 缓冲区容量（以episode为单位）
            sequence_length: 序列长度
        """
        self.episodes = deque(maxlen=capacity)
        self.current_episode = []
        self.sequence_length = sequence_length
        self.capacity = capacity
    
    def __len__(self):
        return self.size()
    
    def store(self, experience: Tuple):
        """存储单步经验（包含通信信息）
        
        Args:
            experience: (state, action, reward, next_state, done)
        """
        self.current_episode.append(experience)
    
    def end_episode(self):
        """结束当前episode并存储"""
        if len(self.current_episode) > 0:
            self.episodes.append(self.current_episode.copy())
            self.current_episode = []
    
    def sample_sequences(self, batch_size: int) -> List[List[Tuple]]:
        """采样序列批次（包含通信信息）
        
        Args:
            batch_size: 批次大小
            
        Returns:
            sequences: 序列批次，每个序列包含通信信息
        """
        if len(self.episodes) == 0:
            return []
        
        sequences = []
        for _ in range(batch_size):
            # 随机选择一个episode
            episode = random.choice(self.episodes)
            
            if len(episode) <= self.sequence_length:
                # 如果episode长度不足，使用整个episode
                sequences.append(episode)
            else:
                # 随机选择一个起始位置
                start_idx = random.randint(0, len(episode) - self.sequence_length)
                sequence = episode[start_idx:start_idx + self.sequence_length]
                sequences.append(sequence)
        
        return sequences
    
    # def sample_with_communication_history(self, batch_size: int) -> Tuple[List[List[Tuple]], List[List[dict]]]:
    #     """采样序列批次并提取通信历史
        
    #     Args:
    #         batch_size: 批次大小
            
    #     Returns:
    #         sequences: 序列批次
    #         communication_histories: 对应的通信历史
    #     """
    #     sequences = self.sample_sequences(batch_size)
    #     communication_histories = []
        
    #     for sequence in sequences:
    #         comm_history = []
    #         for experience in sequence:
    #             if len(experience) > 6:  # 包含通信信息
    #                 comm_history.append(experience[6])
    #             else:
    #                 comm_history.append({})
    #         communication_histories.append(comm_history)
        
    #     return sequences, communication_histories
    
    def size(self) -> int:
        """返回存储的总经验数量"""
        total_experiences = sum(len(episode) for episode in self.episodes)
        total_experiences += len(self.current_episode)
        return total_experiences
    
    def episode_count(self) -> int:
        """返回存储的episode数量"""
        return len(self.episodes)
    
    def clear(self):
        """清空缓冲区"""
        self.episodes.clear()
        self.current_episode.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的episode进行采样"""
        return len(self.episodes) >= batch_size


class NStepSequentialBuffer:
    """支持N-step学习的序列回放缓冲区"""
    
    def __init__(self, capacity: int, sequence_length: int, n_step: int = 3, gamma: float = 0.99):
        """
        Args:
            capacity: 缓冲区容量
            sequence_length: 序列长度
            n_step: N-step返回的步数
            gamma: 折扣因子
        """
        self.episodes = deque(maxlen=capacity)
        self.current_episode = []
        self.sequence_length = sequence_length
        self.n_step = n_step
        self.gamma = gamma
        self.capacity = capacity
    
    def _calculate_n_step_returns(self, episode: List[Tuple]) -> List[Tuple]:
        """计算episode中每个经验的N-step返回"""
        n_step_episode = []
        
        for i in range(len(episode)):
            state, action, _, _, done, hidden_state = episode[i][:6]
            
            # 计算N-step返回
            n_step_reward = 0.0
            n_step_done = done
            n_step_next_state = episode[i][3]
            
            for j in range(min(self.n_step, len(episode) - i)):
                step_idx = i + j
                step_reward = episode[step_idx][2]
                n_step_reward += (self.gamma ** j) * step_reward
                
                if episode[step_idx][4]:  # 如果episode结束
                    n_step_done = True
                    n_step_next_state = episode[step_idx][3]
                    break
                elif j == self.n_step - 1:  # 达到N步
                    n_step_next_state = episode[step_idx][3]
            
            # 构建N-step经验
            n_step_experience = (state, action, n_step_reward, n_step_next_state, n_step_done, hidden_state)
            if len(episode[i]) > 6:  # 包含通信信息
                n_step_experience += (episode[i][6],)
            
            n_step_episode.append(n_step_experience)
        
        return n_step_episode
    
    def store(self, experience: Tuple):
        """存储单步经验"""
        self.current_episode.append(experience)
    
    def end_episode(self):
        """结束episode并计算N-step返回"""
        if len(self.current_episode) > 0:
            n_step_episode = self._calculate_n_step_returns(self.current_episode)
            self.episodes.append(n_step_episode)
            self.current_episode = []
    
    def sample_sequences(self, batch_size: int) -> List[List[Tuple]]:
        """采样序列批次"""
        if len(self.episodes) == 0:
            return []
        
        sequences = []
        for _ in range(batch_size):
            episode = random.choice(self.episodes)
            
            if len(episode) <= self.sequence_length:
                sequences.append(episode)
            else:
                start_idx = random.randint(0, len(episode) - self.sequence_length)
                sequence = episode[start_idx:start_idx + self.sequence_length]
                sequences.append(sequence)
        
        return sequences
    
    def size(self) -> int:
        """返回存储的总经验数量"""
        total_experiences = sum(len(episode) for episode in self.episodes)
        total_experiences += len(self.current_episode)
        return total_experiences
    
    def episode_count(self) -> int:
        """返回存储的episode数量"""
        return len(self.episodes)
    
    def clear(self):
        """清空缓冲区"""
        self.episodes.clear()
        self.current_episode.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """检查是否有足够的episode进行采样"""
        return len(self.episodes) >= batch_size