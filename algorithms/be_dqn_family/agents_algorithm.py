"""@Time    : 2025/7/16 15:32
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : agents_algorithm.py
@Description: 多智能体DQN系列算法主模块 (DQN, DDQN, DRQN, DDRQN)
"""
import os
import numpy as np
from typing import List, Dict, Tuple
import sys
import os
from .belief_system import BeliefSystem

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from algorithms.base_algorithm import BaseAlgorithm, IndependentLearningAlgorithm, register_algorithm
from algorithms.be_dqn_family.agent import DQNAgent, DDQNAgent, DRQNAgent, DDRQNAgent


class MultiAgentDQNBase(IndependentLearningAlgorithm):
    def __init__(self, config, agent_class):
        super().__init__(config)
        self.config = config
        self.enable_communication = getattr(config, 'ENABLE_COMMUNICATION', False)
        self.enable_bayesian = getattr(config, 'ENABLE_BAYESIAN', False)
        
        # 设置当前算法配置，让BaseAgent能获取到正确参数
        algorithm_name = self.__class__.__name__.replace('MA_', '').replace('Algorithm', '')
        self.config._current_algorithm_config = self.config.get_algorithm_config(algorithm_name)
        
        # 根据通信开关选择正确的状态维度
        self.state_dim = config.STATE_DIM_WITH_COMM if self.enable_communication else config.STATE_DIM_NO_COMM

        self.agents = [agent_class(i, config) for i in range(self.n_agents)]
        self.algorithm_type = self.__class__.__name__  # 添加algorithm_type属性

        # 初始化贝叶斯信念系统（每个智能体一个）
        if self.enable_bayesian:
            self.belief_systems = [BeliefSystem(self.n_agents, config.ACTION_DIM) for _ in range(self.n_agents)]
        else:
            self.belief_systems = None

    def reset(self):
        for agent in self.agents:
            agent.reset_episode()
        # 重置贝叶斯信念系统
        if self.enable_bayesian:
            for belief_system in self.belief_systems:
                belief_system.reset_beliefs()

    def select_actions(self, observations: List[Dict], all_communication_datas: Dict[int, Dict] = None) -> Tuple[List[int], List[Dict]]:
        """选择动作并生成通信信息
        
        逻辑：
        1. 如果无人机正在执行任务，选择继续(N_TASKS)
        2. 如果无人机空闲，通过DQN算法选择动作
        3. 生成下一步的通信信息，将动作转换为实际任务ID
        
        all_communication_datas: 格式为 { receiver_id: { sender_id: comm_info } }
        Returns:
            actions: 动作列表
            communication_info: 用于下一步交互的所有无人机的通信信息
        """
        actions = []
        communication_info = {}
        
        for i, agent in enumerate(self.agents):
            obs = observations[i]
            
            # 环境掩码，从 obs 提取 mask 所需信息
            num_tasks = self.config.N_TASKS
            completed_tasks = obs['all_completed_tasks']
            # 生成 mask
            mask = [0] * (num_tasks + 2)
            # 任务动作
            for tid in range(num_tasks):
                if tid not in completed_tasks:
                    mask[tid] = 1
            # continue: UAV 空闲时不能继续
            mask[num_tasks] = 0
            # wait: UAV 空闲时可以选择
            mask[num_tasks + 1] = 1

            if self.enable_communication:
                action, comm_info = agent.select_action(obs, mask, all_communication_datas[i])
                actions.append(action)
                communication_info[i] = comm_info
            else:
                action = agent.select_action(obs, mask)
                actions.append(action)

        if all_communication_datas is not None:
            return actions, communication_info
        return actions

    def _process_communication_with_bayesian(self, all_communication_datas: Dict[int, Dict], 
                                           communication_status: Dict[int, Dict[int, bool]], 
                                           observations: List[Dict]) -> Dict[int, Dict]:
        """
        处理通信数据，在通信失败时使用贝叶斯信念系统估计缺失信息
        
        Args:
            all_communication_datas: 原始通信数据
            communication_status: 通信状态 {sender_id: {receiver_id: success}}
            observations: 当前观测
            
        Returns:
            processed_communication_datas: 处理后的通信数据（包含贝叶斯估计）
        """
        processed_data = {}
        
        # 为每个接收者处理通信数据
        for receiver_id in range(self.n_agents):
            processed_data[receiver_id] = {}
            belief_system = self.belief_systems[receiver_id]
            
            # 处理每个发送者的通信
            for sender_id in range(self.n_agents):
                if sender_id == receiver_id:
                    continue

                comm_success = communication_status[sender_id][receiver_id]
                if comm_success:
                    # 通信成功：使用真实数据并更新信念
                    processed_data[receiver_id][sender_id] = all_communication_datas[sender_id]
                    # 更新贝叶斯信念系统
                    belief_system.update_with_real_observation(sender_id, processed_data[receiver_id][sender_id])
                    
                else:
                    # 通信失败：使用贝叶斯估计
                    # print(f"这里是使用了贝叶斯")
                    estimated_data = self._generate_bayesian_estimate(
                        belief_system, sender_id, observations[receiver_id]
                    )
                    processed_data[receiver_id][sender_id] = estimated_data
                    
                    # 更新信念系统（预测更新）
                    belief_system.predict_without_observation(sender_id)
                    
        return processed_data
    
    def _generate_bayesian_estimate(self, belief_system: BeliefSystem, 
                                  sender_id: int, receiver_obs: Dict) -> Dict:
        """
        使用贝叶斯信念系统生成估计的通信信息
        当 sender->receiver 的通信失败时，
        基于 receiver 的 belief_system 对 sender 的信息作估计（位置、任务、置信度等）。

        Args:
            belief_system: 贝叶斯信念系统
            sender_id: 发送者ID
            receiver_obs: 接收者的观测
            
        Returns:
            estimated_comm_info: 估计的通信信息
        """
        # 获取邻居状态估计
        neighbor_estimate = belief_system.get_neighbor_state_estimate(sender_id)
        
        # 估计位置（高斯分布采样）
        estimated_position = neighbor_estimate['estimated_position']
        position_variance = neighbor_estimate['position_variance']
        
        # 添加高斯噪声到位置估计
        noise_x = np.random.normal(0, np.sqrt(position_variance))
        noise_y = np.random.normal(0, np.sqrt(position_variance))
        
        estimated_pos = (
            max(0, min(self.config.MAP_SIZE[0], estimated_position[0] + noise_x)),
            max(0, min(self.config.MAP_SIZE[1], estimated_position[1] + noise_y))
        )
        
        # 估计任务ID（狄利克雷分布采样）
        available_tasks = [i for i in range(self.config.N_TASKS) 
                          if i not in receiver_obs['all_completed_tasks']]
        
        estimated_task_id = belief_system.estimate_neighbor_task_selection(
            sender_id, available_tasks
        )
        
        if estimated_task_id is None:
            estimated_task_id = -1  # 无法估计时设为-1
            
        # 计算置信度
        confidence = self._calculate_confidence(neighbor_estimate)
        
        # 生成估计的通信信息
        estimated_comm_info = {
            'sender_id': sender_id,
            'step_idx': receiver_obs['current_step'],
            'position': estimated_pos,
            'last_action_task': estimated_task_id,
            'confidence': confidence
        }
        
        return estimated_comm_info
    
    def _calculate_confidence(self, neighbor_estimate: Dict) -> float:
        """
        计算贝叶斯估计的置信度
        
        置信度计算基于以下因素：
        1. 信念系统的整体置信度
        2. 位置不确定性（方差）
        3. 时间因素（距离上次通信的时间）
        4. 观测历史的丰富程度
        
        Args:
            belief_system: 贝叶斯信念系统
            sender_id: 发送者ID
            neighbor_estimate: 邻居状态估计
            
        Returns:
            confidence: 置信度 [0, 1]
        """
        # 基础置信度（来自信念系统）
        base_confidence = neighbor_estimate['confidence']
        
        # 位置不确定性因子
        position_variance = neighbor_estimate['position_variance']
        max_variance = 300.0  # 最大方差（来自belief_system.py）
        position_factor = 1.0 - min(position_variance / max_variance, 1.0)
        
        # 时间因子
        time_since_comm = neighbor_estimate['time_since_last_comm']
        max_time = 20.0  # 最大时间间隔
        time_factor = max(0.0, 1.0 - time_since_comm / max_time)
        
        # 通信成功因子
        comm_success_factor = 1.0 if neighbor_estimate['communication_success'] else 0.5
        
        # 综合置信度计算（加权平均）
        confidence = (
            0.4 * base_confidence +
            0.2 * position_factor +
            0.2 * time_factor +
            0.2 * comm_success_factor
        )
        
        # 确保置信度在合理范围内
        confidence = max(0.1, min(0.9, confidence))  # 贝叶斯估计的置信度不应该达到1.0
        
        return confidence

    def update(self, experiences: List[Tuple]) -> Dict[str, float]:
        """更新所有智能体
        
        Args:
            experiences: List of (uav_id, experience) tuples
        """
        losses = []
        epsilons = []
        # updates_count = 0

        # # 1) 存储新经验（仅存，不训练） 处理新的经验格式：(uav_id, experience)
        for uav_id, experience in experiences:
            if uav_id < len(self.agents):
                agent = self.agents[uav_id]
                result = agent.store_experience_and_train(experience)
                if result is not None:
                    losses.append(result['loss'])
                #     updates_count += 1

        # 收集所有智能体的epsilon值
        for agent in self.agents:
            epsilons.append(getattr(agent, 'epsilon', 0.0))

        return {
            'average_loss': np.mean(losses) if losses else 0.0,
            'average_epsilon': np.mean(epsilons),
            'min_epsilon': min(epsilons),
            'max_epsilon': max(epsilons)
            # 'agents_trained': updates_count
        }

    def save_models(self, save_path: str):
        """保存模型"""
        os.makedirs(save_path, exist_ok=True)
        for i, agent in enumerate(self.agents):
            agent_save_path = os.path.join(save_path, f"{self.algorithm_type.lower()}_agent_{i}.pth")
            agent.save_model(agent_save_path)

    def load_models(self, load_path: str):
        """加载模型"""
        for i, agent in enumerate(self.agents):
            agent_load_path = os.path.join(load_path, f"{self.algorithm_type.lower()}_agent_{i}.pth")
            if os.path.exists(agent_load_path):
                agent.load_model(agent_load_path)

    def reset_episode(self):
        """重置episode"""
        super().reset_episode()
        for agent in self.agents:
            agent.reset_episode()

    def set_training_mode(self, training: bool):
        """设置训练模式"""
        for agent in self.agents:
            agent.set_training_mode(training)

    def get_training_info(self) -> Dict:
        """获取训练信息"""
        info = super().get_training_info()
        info.update({
            'algorithm_type': self.algorithm_type,
            'buffer_sizes': [len(agent.replay_buffer) if hasattr(agent, 'replay_buffer') else 0 for agent in self.agents],
            'step_counts': [getattr(agent, 'step_count', 0) for agent in self.agents],
            'epsilons': [getattr(agent, 'epsilon', 0.0) for agent in self.agents]
        })
        return info



@register_algorithm('MA_DQN')
class MA_DQNAlgorithm(MultiAgentDQNBase):
    def __init__(self, config):
        super().__init__(config, agent_class=DQNAgent)

@register_algorithm('MA_DDQN')
class MA_DDQNAlgorithm(MultiAgentDQNBase):
    def __init__(self, config):
        super().__init__(config, agent_class=DDQNAgent)

@register_algorithm('MA_DRQN')
class MA_DRQNAlgorithm(MultiAgentDQNBase):
    def __init__(self, config):
        super().__init__(config, agent_class=DRQNAgent)

@register_algorithm('MA_DDRQN')
class MA_DDRQNAlgorithm(MultiAgentDQNBase):
    def __init__(self, config):
        super().__init__(config, agent_class=DDRQNAgent)
    

