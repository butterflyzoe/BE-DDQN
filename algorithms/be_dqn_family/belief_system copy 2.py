"""
@Time    : 2025/7/3 13:49
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : belief_system.py
"""
# !/usr/bin/env python3
"""
algorithms/be_dqn/belief_system.py
狄利克雷信念系统实现
"""

import numpy as np
from typing import Dict, Tuple, Optional


class BeliefSystem:
    """
    狄利克雷信念系统

    维护对其他UAV的信念，包括：
    1. 位置信念（高斯分布）
    2. 任务偏好信念（狄利克雷分布）
    3. 通信状态和置信度
    """

    def __init__(self, n_uavs: int, action_dim: int = 43):
        """
        初始化信念系统

        Args:
            n_uavs: UAV总数
            action_dim: 动作空间维度
        """
        self.n_uavs = n_uavs
        self.action_dim = action_dim
        self.current_time = 0.0

        # 邻居信念字典
        self.neighbor_beliefs = {}

        # 初始化所有邻居的信念
        for neighbor_id in range(n_uavs):
            self.neighbor_beliefs[neighbor_id] = {
                # 位置信念（高斯分布参数）
                'position': {
                    'mean': (500.0, 500.0),  # 初始位置估计（地图中心）
                    'variance': 200.0  # 初始不确定性（根据1000x1000地图调整）
                },
                
                # 历史轨迹记录（用于任务推理）
                'position_history': [],  # 存储历史位置
                'action_history': [],    # 存储历史动作
                'inferred_task_history': [],  # 推断的任务历史

                # 任务偏好信念（狄利克雷分布参数）
                'task_preference': {
                    'alpha': np.ones(action_dim),  # 狄利克雷参数
                    'total_observations': 0  # 总观测次数
                },

                # 通信和时间信息
                'last_comm_time': 0.0,  # 最后通信时间
                'confidence': 0.5,  # 整体置信度
                'current_task': None,  # 当前任务估计
                'consecutive_failures': 0  # 连续通信失败次数
            }

    def update_after_step(self, agent_id: int, communication_results: Dict):
        """
        在step结束后更新信念

        Args:
            agent_id: 当前智能体ID
            communication_results: 通信结果字典
        """
        # 获取当前step的实际时间（如果communication_results中包含step_idx）
        if communication_results and list(communication_results.values())[0].get('step_idx') is not None:
            # 使用实际step索引作为时间
            self.current_time = list(communication_results.values())[0].get('step_idx')
        else:
            # 如果没有step_idx信息，则按照1秒递增
            self.current_time += 1.0

        for neighbor_id, comm_result in communication_results.items():
            if neighbor_id != agent_id:  # 不更新自己的信念
                # 检查通信是否成功（position不为None表示成功）
                if comm_result.get('position') is not None:
                    # 通信成功：用真实数据更新
                    self.update_with_real_observation(neighbor_id, comm_result)
                else:
                    # 通信失败：预测更新
                    self.predict_without_observation(neighbor_id)

    def update_with_real_observation(self, neighbor_id: int, real_data: Dict):
        """
        用真实观测数据更新信念

        Args:
            neighbor_id: 邻居ID
            real_data: 真实状态数据
        """
        if neighbor_id not in self.neighbor_beliefs:
            return

        belief = self.neighbor_beliefs[neighbor_id]

        # 1. 更新位置信念
        if 'position' in real_data:
            belief['position']['mean'] = real_data['position']
            belief['position']['variance'] = 1.0  # 重置为低不确定性
            
            # 记录位置历史（保留最近20个）
            belief['position_history'].append(real_data['position'])
            if len(belief['position_history']) > 100:
                belief['position_history'].pop(0)

        # 2. 更新任务偏好信念
        if 'last_action' in real_data and real_data['last_action'] is not None:
            action_id = real_data['last_action']
            if 0 <= action_id < self.action_dim:
                # 增加对应动作的狄利克雷参数
                belief['task_preference']['alpha'][action_id] += 1.0
                belief['task_preference']['total_observations'] += 1
                
                # 记录动作历史（保留最近20个）
                belief['action_history'].append(action_id)
                if len(belief['action_history']) > 100:
                    belief['action_history'].pop(0)

        # 3. 更新当前任务信息
        belief['current_task'] = real_data.get('current_task', None)

        # 4. 更新时间和置信度
        belief['last_comm_time'] = self.current_time
        belief['confidence'] = 1.0  # 真实观测，置信度最高
        belief['consecutive_failures'] = 0  # 重置失败计数

    def predict_without_observation(self, neighbor_id: int):
        """
        没有观测时的预测更新

        Args:
            neighbor_id: 邻居ID
        """
        if neighbor_id not in self.neighbor_beliefs:
            return

        belief = self.neighbor_beliefs[neighbor_id]

        # 1. 位置预测：改进方差增长机制
        dt = self.current_time - belief['last_comm_time']
        
        # 确保dt是正数，防止时间逻辑错误
        if dt < 0:
            dt = 0
            
        # 方差增长与实际配置的飞行速度相关，避免过度增长
        v_max = 25.0  # 使用配置中的FLIGHT_SPEED
        variance_increment = min((v_max * dt) ** 2 * 0.05, 50.0)  # 减少方差增长速度
        belief['position']['variance'] += variance_increment
        belief['position']['variance'] = min(belief['position']['variance'], 200.0)  # 降低最大方差

        # 2. 改进置信度衰减：使用更保守的衰减
        lambda_decay = 0.005  # 进一步降低衰减系数
        belief['confidence'] *= np.exp(-lambda_decay * dt)
        belief['confidence'] = max(belief['confidence'], 0.3)  # 提高最小置信度

        # 3. 更新连续失败次数
        belief['consecutive_failures'] += 1

        # 4. 如果失联时间过长，基于历史信息推理任务
        # 注意：在400步的episode中，5步已经是相当长的时间
        if dt > 5:  # 调整失联阈值为更合理的值
            # 基于历史动作推理可能的当前任务
            if len(belief['action_history']) > 0:
                # 使用最近的动作作为推测
                recent_action = belief['action_history'][-1]
                if recent_action < 40:  # 如果是任务选择动作
                    belief['current_task'] = recent_action
                    belief['confidence'] = max(belief['confidence'], 0.4)  # 基于历史的推理置信度
            else:
                belief['current_task'] = None
                belief['confidence'] = 0.3

    def predict_neighbor_action(self, neighbor_id: int, available_tasks: list) -> np.ndarray:
        """
        基于狄利克雷分布预测邻居动作概率

        Args:
            neighbor_id: 邻居ID
            available_tasks: 可用任务列表

        Returns:
            action_probs: 动作概率分布
        """
        if neighbor_id not in self.neighbor_beliefs:
            # 如果没有信念，返回均匀分布
            return np.ones(self.action_dim) / self.action_dim

        belief = self.neighbor_beliefs[neighbor_id]
        alpha = belief['task_preference']['alpha'].copy()

        # 如果观测太少，使用较平滑的分布
        if belief['task_preference']['total_observations'] < 3:
            alpha += 2.0  # 增加更多平滑项，提高稳定性

        # 根据置信度调整分布 - 改进策略
        confidence = belief['confidence']
        if confidence < 0.6:  # 提高阈值
            # 低置信度时，更保守地趋向于均匀分布
            uniform_alpha = np.ones(self.action_dim) * 0.5
            # 使用更平滑的插值
            blend_factor = max(0.3, confidence)  # 确保最小混合因子
            alpha = blend_factor * alpha + (1 - blend_factor) * uniform_alpha

        # 屏蔽不可用的任务 - 改进策略
        for i in range(min(40, len(alpha))):  # 只处理任务选择动作
            if i not in available_tasks:
                alpha[i] = 0.05  # 设为更小的值，但不为0

        # 归一化得到概率
        action_probs = alpha / np.sum(alpha)
        return action_probs

    def get_neighbor_state_estimate(self, neighbor_id: int) -> Dict:
        """
        获取邻居状态估计

        Args:
            neighbor_id: 邻居ID

        Returns:
            estimate: 状态估计字典
        """
        if neighbor_id not in self.neighbor_beliefs:
            return {
                'estimated_position': (500, 500),
                'position_variance': 100.0,
                'confidence': 0.1,
                'current_task': None,
                'communication_success': False,
                'consecutive_failures': 999
            }

        belief = self.neighbor_beliefs[neighbor_id]

        return {
            'estimated_position': belief['position']['mean'],
            'position_variance': belief['position']['variance'],
            'confidence': belief['confidence'],
            'current_task': belief['current_task'],
            'communication_success': belief['confidence'] > 0.8,  # 高置信度认为通信成功
            'consecutive_failures': belief['consecutive_failures'],
            'time_since_last_comm': self.current_time - belief['last_comm_time'],
            'last_action': belief['action_history'][-1] if belief['action_history'] else -1  # 最后动作
        }

    def get_action_preference_strength(self, neighbor_id: int, action_id: int) -> float:
        """
        获取邻居对特定动作的偏好强度

        Args:
            neighbor_id: 邻居ID
            action_id: 动作ID

        Returns:
            strength: 偏好强度 [0, 1]
        """
        if (neighbor_id not in self.neighbor_beliefs or
                action_id < 0 or action_id >= self.action_dim):
            return 0.0

        belief = self.neighbor_beliefs[neighbor_id]
        alpha = belief['task_preference']['alpha']
        total_alpha = np.sum(alpha)

        if total_alpha == 0:
            return 0.0

        # 归一化的偏好强度
        preference = alpha[action_id] / total_alpha

        # 考虑置信度
        confidence = belief['confidence']
        return preference * confidence

    def estimate_neighbor_task_selection(self, neighbor_id: int,
                                         current_tasks: list) -> Optional[int]:
        """
        估计邻居最可能选择的任务

        Args:
            neighbor_id: 邻居ID
            current_tasks: 当前可用任务列表

        Returns:
            task_id: 最可能的任务ID，如果无法估计则返回None
        """
        if neighbor_id not in self.neighbor_beliefs:
            return None

        belief = self.neighbor_beliefs[neighbor_id]

        # 如果失联太久，无法可靠估计
        # 在400步的episode中，10步已经是相当长的时间
        if self.current_time - belief['last_comm_time'] > 10:  # 调整为更合理的时间阈值
            return None

        # 预测动作概率
        action_probs = self.predict_neighbor_action(neighbor_id, current_tasks)

        # 只考虑任务选择动作（0-39）
        task_probs = action_probs[:40]

        # 找到概率最高的可用任务
        best_task = None
        best_prob = 0.0

        for task_id in current_tasks:
            if task_id < len(task_probs) and task_probs[task_id] > best_prob:
                best_prob = task_probs[task_id]
                best_task = task_id

        # 极大降低概率阈值，使其几乎总是返回估计的任务
        if best_prob > 0.001:  # 极大降低阈值
            return best_task

        return None

    def update_position_prediction(self, neighbor_id: int,
                                   predicted_movement: Tuple[float, float]):
        """
        更新位置预测（基于运动模型）

        Args:
            neighbor_id: 邻居ID
            predicted_movement: 预测的移动向量 (dx, dy)
        """
        if neighbor_id not in self.neighbor_beliefs:
            return

        belief = self.neighbor_beliefs[neighbor_id]

        # 更新位置均值
        current_pos = belief['position']['mean']
        new_pos = (
            current_pos[0] + predicted_movement[0],
            current_pos[1] + predicted_movement[1]
        )
        belief['position']['mean'] = new_pos

        # 增加不确定性（运动预测的误差）
        belief['position']['variance'] += 1.0

    def get_uncertainty_level(self, neighbor_id: int) -> float:
        """
        获取对邻居的整体不确定性水平

        Args:
            neighbor_id: 邻居ID

        Returns:
            uncertainty: 不确定性水平 [0, 1]，0表示完全确定，1表示完全不确定
        """
        if neighbor_id not in self.neighbor_beliefs:
            return 1.0  # 完全不确定

        belief = self.neighbor_beliefs[neighbor_id]

        # 综合多个因素计算不确定性
        # 1. 置信度因素
        confidence_uncertainty = 1.0 - belief['confidence']

        # 2. 时间因素
        time_since_comm = self.current_time - belief['last_comm_time']
        time_uncertainty = min(time_since_comm / 20.0, 1.0)  # 20步后达到最大不确定性

        # 3. 位置不确定性
        position_uncertainty = min(belief['position']['variance'] / 100.0, 1.0)

        # 4. 观测数量因素
        observation_uncertainty = 1.0 / (1.0 + belief['task_preference']['total_observations'])

        # 综合不确定性（加权平均）
        total_uncertainty = (
                0.3 * confidence_uncertainty +
                0.3 * time_uncertainty +
                0.2 * position_uncertainty +
                0.2 * observation_uncertainty
        )

        return np.clip(total_uncertainty, 0.0, 1.0)

    def reset_beliefs(self):
        """重置所有信念（新episode开始时调用）"""
        self.current_time = 0.0

        for neighbor_id in self.neighbor_beliefs:
            self.neighbor_beliefs[neighbor_id] = {
                'position': {
                    'mean': (100.0, 100.0),
                    'variance': 50.0
                },
                
                # 历史轨迹记录（用于任务推理）
                'position_history': [],  # 存储历史位置
                'action_history': [],    # 存储历史动作
                'inferred_task_history': [],  # 推断的任务历史
                
                'task_preference': {
                    'alpha': np.ones(self.action_dim),
                    'total_observations': 0
                },
                'last_comm_time': 0.0,
                'confidence': 0.5,
                'current_task': None,
                'consecutive_failures': 0
            }

    def get_belief_summary(self) -> Dict:
        """
        获取信念系统总结（用于调试和分析）

        Returns:
            summary: 信念总结字典
        """
        summary = {
            'current_time': self.current_time,
            'neighbors': {}
        }

        for neighbor_id, belief in self.neighbor_beliefs.items():
            neighbor_summary = {
                'position_estimate': belief['position']['mean'],
                'position_uncertainty': belief['position']['variance'],
                'confidence': belief['confidence'],
                'current_task': belief['current_task'],
                'observations_count': belief['task_preference']['total_observations'],
                'time_since_comm': self.current_time - belief['last_comm_time'],
                'consecutive_failures': belief['consecutive_failures'],
                'top_preferred_actions': self.get_top_preferred_actions(neighbor_id, 3)
            }
            summary['neighbors'][neighbor_id] = neighbor_summary

        return summary

    def get_top_preferred_actions(self, neighbor_id: int, top_k: int = 3) -> list:
        """
        获取邻居最偏好的前k个动作

        Args:
            neighbor_id: 邻居ID
            top_k: 返回前k个

        Returns:
            top_actions: (action_id, preference_score) 列表
        """
        if neighbor_id not in self.neighbor_beliefs:
            return []

        belief = self.neighbor_beliefs[neighbor_id]
        alpha = belief['task_preference']['alpha']

        # 计算偏好分数
        total_alpha = np.sum(alpha)
        if total_alpha == 0:
            return []

        preferences = alpha / total_alpha

        # 获取前k个
        top_indices = np.argsort(preferences)[-top_k:][::-1]  # 降序
        top_actions = [(int(idx), float(preferences[idx])) for idx in top_indices]

        return top_actions