"""
@Time    : 2025/7/3 13:49
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : belief_system.py
"""
# !/usr/bin/env python3
"""
algorithms/be_dqn/belief_system.py
贝叶斯信念系统实现 - 重构版
"""

import numpy as np
import math
from typing import Dict, Tuple, Optional, List, Any
from scipy.stats import multivariate_normal
from scipy.special import softmax


class BeliefSystem:
    """
    贝叶斯信念系统 - 重构版

    维护对其他UAV的信念，包括：
    1. 位置信念（多元高斯分布）
    2. 任务偏好信念（狄利克雷分布）
    3. 任务-位置关联模型
    4. 通信状态和置信度
    """

    def __init__(self, n_uavs: int, action_dim: int = 43, task_locations=None, map_size=(1000, 1000)):
        """
        初始化信念系统

        Args:
            n_uavs: UAV总数
            action_dim: 动作空间维度
            task_locations: 任务位置列表，格式为[(x1,y1), (x2,y2), ...]
            map_size: 地图大小
        """
        self.n_uavs = n_uavs
        self.action_dim = action_dim
        self.current_time = 0.0
        self.map_size = map_size
        
        # 任务位置信息（如果提供）
        self.task_locations = task_locations if task_locations is not None else []
        
        # 任务-位置关联模型参数
        self.position_task_sigma = 150.0  # 位置与任务关联的高斯模型标准差
        self.task_transition_matrix = np.ones((action_dim, action_dim)) * 0.01
        np.fill_diagonal(self.task_transition_matrix, 0.8)  # 默认任务转换矩阵，倾向于继续当前任务
        
        # 位置预测模型参数
        self.v_max = 25.0  # 最大速度估计 # 这个错了 是25
        self.variance_increment = 5.0  # 每时间单位的方差增量
        self.lambda_decay = 0.05  # 置信度衰减系数
        
        # 邻居信念字典
        self.neighbor_beliefs = {}

        # 初始化所有邻居的信念
        for neighbor_id in range(n_uavs):
            self.neighbor_beliefs[neighbor_id] = self._create_initial_belief()
    
    def _create_initial_belief(self):
        """创建初始信念状态"""
        return {
            # 位置信念（多元高斯分布参数）
            'position': {
                'mean': np.array([self.map_size[0]/2, self.map_size[1]/2]),  # 初始位置估计（地图中心）
                'covariance': np.eye(2) * 100.0,  # 初始不确定性
                'velocity': np.zeros(2)  # 初始速度估计
            },
            'position_history': [],  # 位置历史记录
            'action_history': [],    # 动作历史记录
            
            # 任务偏好信念（狄利克雷分布参数）
            'task_preference': {
                'alpha': np.ones(self.action_dim) * 1.0,  # 均匀先验
                'total_observations': 0.0
            },
            
            # 当前任务估计
            'current_task': None,
            'task_history': [],  # 任务历史记录
            'task_duration': {},  # 每个任务的持续时间统计
            
            # 通信相关
            'last_comm_time': 0.0,
            'consecutive_failures': 0,
            'confidence': 1.0,  # 初始置信度
            
            # 任务-位置关联模型
            'task_position_model': {}  # 每个任务的位置分布模型
        }
    
    def update_with_real_observation(self, neighbor_id: int, comm_data: Dict):
        """
        根据真实观测更新对邻居的信念
        
        Args:
            neighbor_id: 邻居ID
            comm_data: 通信数据，包含位置、动作等信息
        """
        # 从通信数据中提取信息
        position = comm_data['position']
        action = comm_data['last_action_task']
        current_time = comm_data.get('step_idx', self.current_time)
        # 更新当前时间
        self.current_time = current_time
        
        # 获取当前信念
        belief = self.neighbor_beliefs[neighbor_id]
        
        # 计算自上次通信以来的时间差
        dt = current_time - belief['last_comm_time']
        
        # 1. 更新位置信念
        observed_position = np.array(position)
        
        # 如果有位置历史，计算速度
        if len(belief['position_history']) > 0:
            last_pos, last_time = belief['position_history'][-1]
            if dt > 0:
                velocity = (observed_position - last_pos) / dt
                # 平滑速度估计 (指数移动平均)
                alpha = 0.7  # 平滑因子
                belief['position']['velocity'] = alpha * velocity + (1 - alpha) * belief['position']['velocity']
        
        # 更新位置均值和协方差
        belief['position']['mean'] = observed_position
        belief['position']['covariance'] = np.eye(2) * 10.0  # 观测后的低不确定性
        
        # 添加到位置历史
        belief['position_history'].append((observed_position, current_time))
        # 保持历史记录在合理大小
        if len(belief['position_history']) > 50:
            belief['position_history'] = belief['position_history'][-50:]
        
        # 2. 更新动作历史
        belief['action_history'].append(action)
        if len(belief['action_history']) > 100:
            belief['action_history'] = belief['action_history'][-100:]
        
        # 3. 更新任务偏好（如果是任务选择动作）
        if action < 40:  # 假设0-39是任务选择动作
            # 更新当前任务
            belief['current_task'] = action
            belief['task_history'].append((current_time, action))
            
            # 更新任务持续时间统计
            if action in belief['task_duration']:
                belief['task_duration'][action]['count'] += 1
                belief['task_duration'][action]['total_time'] += dt
            else:
                belief['task_duration'][action] = {'count': 1, 'total_time': dt}
            
            # 更新狄利克雷分布参数
            belief['task_preference']['alpha'][action] += 1.0
            belief['task_preference']['total_observations'] += 1.0
            
            # 更新任务-位置关联模型
            if action not in belief['task_position_model']:
                belief['task_position_model'][action] = {
                    'positions': [],
                    'mean': observed_position,
                    'covariance': np.eye(2) * 100.0
                }
            
            # 添加位置观测并更新模型
            positions = belief['task_position_model'][action]['positions']
            positions.append(observed_position)
            
            # 如果有足够的观测，更新位置分布
            if len(positions) >= 2:
                positions_array = np.array(positions)
                mean = np.mean(positions_array, axis=0)
                # 添加小的正则化项避免奇异矩阵
                cov = np.cov(positions_array.T) + np.eye(2) * 1e-6
                
                belief['task_position_model'][action]['mean'] = mean
                belief['task_position_model'][action]['covariance'] = cov
        
        # 4. 更新通信状态
        belief['last_comm_time'] = current_time
        belief['consecutive_failures'] = 0
        belief['confidence'] = 1.0  # 观测后恢复满置信度
        
        return belief
    
    def predict_without_observation(self, neighbor_id: int):
        """
        当没有观测时，预测邻居的状态
        
        Args:
            neighbor_id: 邻居ID
        """
        # 计算时间增量
        belief = self.neighbor_beliefs[neighbor_id]
        dt = self.current_time - belief['last_comm_time']
        belief = self.neighbor_beliefs[neighbor_id]
        
        # 1. 更新位置估计 - 使用运动模型
        mean = belief['position']['mean']
        velocity = belief['position']['velocity']
        covariance = belief['position']['covariance']
        
        # 线性预测位置
        predicted_mean = mean + velocity * dt
        
        # 边界检查
        predicted_mean[0] = max(0, min(self.map_size[0], predicted_mean[0]))
        predicted_mean[1] = max(0, min(self.map_size[1], predicted_mean[1]))
        
        # 增加不确定性
        speed = np.linalg.norm(velocity)
        uncertainty_factor = 1.0 + min(2.0, speed * dt / 50.0)
        predicted_covariance = covariance * uncertainty_factor + np.eye(2) * self.variance_increment * dt
        
        # 更新位置信念
        belief['position']['mean'] = predicted_mean
        belief['position']['covariance'] = predicted_covariance
        
        # 2. 更新置信度 - 非线性衰减
        # 根据观测总数调整衰减参数
        total_obs = belief['task_preference']['total_observations']
        base_decay = self.lambda_decay * (1.0 - min(0.5, total_obs / 100.0))
        
        # 计算衰减因子
        time_factor = 1.0 + 0.2 * math.log(1 + dt/5.0)
        decay_factor = base_decay * time_factor
        
        # 根据观测总数调整最小置信度
        min_confidence = 0.3
        if total_obs > 10:
            min_confidence = 0.3 + min(0.4, total_obs / 100.0)
        
        # 应用非线性衰减
        belief['confidence'] = max(
            min_confidence,
            belief['confidence'] * math.exp(-decay_factor * dt)
        )
        
        # 3. 任务推断 - 基于位置和历史
        if dt > 5:  # 只有当通信中断一段时间后才进行任务推断
            inferred_task = self._infer_current_task(neighbor_id)
            if inferred_task is not None:
                belief['current_task'] = inferred_task
                belief['task_history'].append((self.current_time, inferred_task))
        
        # 更新连续失败次数
        belief['consecutive_failures'] += 1
        
        return belief
    
    def _infer_current_task(self, neighbor_id: int) -> Optional[int]:
        """
        推断邻居当前最可能执行的任务
        
        结合以下因素:
        1. 当前位置与任务位置的关系
        2. 历史任务偏好
        3. 任务转换概率
        4. 任务持续时间统计
        """
        belief = self.neighbor_beliefs[neighbor_id]
        current_position = belief['position']['mean']
        position_cov = belief['position']['covariance']
        
        # 如果没有足够的历史数据，使用简单策略
        if belief['task_preference']['total_observations'] < 5:
            if len(belief['task_history']) > 0:
                return belief['task_history'][-1][1]  # 返回最近的任务
            return None
        
        # 1. 计算位置因素 - 当前位置与各任务位置的关系
        position_scores = np.ones(self.action_dim) * 0.1  # 基础分数
        
        # 如果有任务位置信息
        if self.task_locations and len(self.task_locations) > 0:
            for task_id, task_loc in enumerate(self.task_locations[:40]):  # 只考虑任务动作
                if task_id >= 40:
                    break
                    
                # 计算位置与任务的距离
                task_pos = np.array(task_loc)
                distance = np.linalg.norm(current_position - task_pos)
                
                # 使用高斯核计算位置分数
                position_scores[task_id] = np.exp(-0.5 * (distance / self.position_task_sigma)**2)
        
        # 如果有任务-位置关联模型，使用它来计算分数
        for task_id in range(40):  # 只考虑任务动作
            if task_id in belief['task_position_model']:
                task_model = belief['task_position_model'][task_id]
                if len(task_model['positions']) >= 2:
                    # 计算当前位置在该任务位置分布下的概率密度
                    try:
                        density = multivariate_normal.pdf(
                            current_position, 
                            mean=task_model['mean'], 
                            cov=task_model['covariance']
                        )
                        # 归一化并增强效果
                        position_scores[task_id] = max(position_scores[task_id], density * 100)
                    except:
                        # 如果计算失败，使用距离度量
                        distance = np.linalg.norm(current_position - task_model['mean'])
                        position_scores[task_id] = max(
                            position_scores[task_id],
                            np.exp(-0.5 * (distance / self.position_task_sigma)**2)
                        )
        
        # 2. 计算任务偏好因素
        preference_scores = belief['task_preference']['alpha'][:40] / np.sum(belief['task_preference']['alpha'][:40])
        
        # 3. 计算任务转换因素
        transition_scores = np.ones(40) * 0.1  # 基础分数
        if belief['current_task'] is not None and belief['current_task'] < 40:
            last_task = belief['current_task']
            transition_scores = self.task_transition_matrix[last_task, :40]
        
        # 4. 计算任务持续时间因素
        duration_scores = np.ones(40) * 0.1  # 基础分数
        for task_id in range(40):
            if task_id in belief['task_duration']:
                # 平均持续时间越长，分数越高
                avg_duration = belief['task_duration'][task_id]['total_time'] / belief['task_duration'][task_id]['count']
                duration_scores[task_id] = min(1.0, avg_duration / 10.0)  # 归一化
        
        # 5. 计算最近任务历史因素
        history_scores = np.ones(40) * 0.1  # 基础分数
        if len(belief['task_history']) > 0:
            # 获取最近的任务历史
            recent_history = belief['task_history'][-10:]
            for _, task_id in recent_history:
                if task_id < 40:
                    history_scores[task_id] += 0.2  # 增加最近执行过的任务的分数
        
        # 综合所有因素，计算最终分数
        # 根据置信度调整权重
        confidence = belief['confidence']
        w_position = 0.3 + 0.2 * (1 - confidence)  # 置信度低时增加位置权重
        w_preference = 0.2 * confidence  # 置信度高时增加偏好权重
        w_transition = 0.2 * confidence  # 置信度高时增加转换权重
        w_duration = 0.1
        w_history = 0.2
        
        final_scores = (
            w_position * position_scores +
            w_preference * preference_scores +
            w_transition * transition_scores +
            w_duration * duration_scores +
            w_history * history_scores
        )
        
        # 选择得分最高的任务
        best_task = np.argmax(final_scores)
        
        # 如果最高分数太低，表示不确定
        if final_scores[best_task] < 0.1:
            return None
            
        return best_task
    
    def get_neighbor_state_estimate(self, neighbor_id: int) -> Dict[str, Any]:
        """
        获取对邻居的当前估计
        
        Returns:
            包含以下键的字典:
            - estimated_position: (x, y) 估计位置
            - position_variance: 位置方差
            - confidence: 置信度
            - current_task: 当前估计的任务
            - communication_success: 通信是否成功
            - consecutive_failures: 连续通信失败次数
            - time_since_last_comm: 自上次通信以来的时间
            - last_action: 最后观测到的动作
        """
        belief = self.neighbor_beliefs[neighbor_id]
        
        # 计算自上次通信以来的时间
        time_since_last_comm = self.current_time - belief['last_comm_time']
        
        # 获取最后观测到的动作
        last_action = belief['action_history'][-1] if belief['action_history'] else None
        
        # 计算位置方差（使用协方差矩阵的迹）
        position_variance = np.trace(belief['position']['covariance']) / 2.0
        
        return {
            'estimated_position': tuple(belief['position']['mean']),
            'position_variance': position_variance,
            'confidence': belief['confidence'],
            'current_task': belief['current_task'],
            'communication_success': belief['consecutive_failures'] == 0,
            'consecutive_failures': belief['consecutive_failures'],
            'time_since_last_comm': time_since_last_comm,
            'last_action': last_action
        }
    
    def get_action_preference_strength(self, neighbor_id: int, action: int) -> float:
        """
        获取邻居对特定动作的偏好强度
        
        Args:
            neighbor_id: 邻居ID
            action: 动作ID
            
        Returns:
            归一化的偏好强度 [0, 1]
        """
        belief = self.neighbor_beliefs[neighbor_id]
        alpha = belief['task_preference']['alpha']
        
        # 计算归一化的偏好强度
        total_alpha = np.sum(alpha)
        if total_alpha > 0:
            preference = alpha[action] / total_alpha
            
            # 根据置信度调整
            confidence = belief['confidence']
            adjusted_preference = preference * confidence
            
            return adjusted_preference
        
        return 0.0
    
    def estimate_neighbor_task_selection(self, neighbor_id: int, available_tasks: List[int] = None) -> Optional[int]:
        """
        估计邻居最可能选择的任务
        
        Args:
            neighbor_id: 邻居ID
            available_tasks: 可用任务列表
            
        Returns:
            估计的任务ID，如果置信度太低则返回None
        """
        belief = self.neighbor_beliefs[neighbor_id]
        
        # 如果置信度太低，返回None
        if belief['confidence'] < 0.3:
            return None
            
        # 如果通信中断时间太长，返回None
        time_since_last_comm = self.current_time - belief['last_comm_time']
        if time_since_last_comm > 15.0:
            return None
        
        # 如果提供了可用任务列表，检查当前任务是否在可用列表中
        if available_tasks is not None and belief['current_task'] is not None:
            if belief['current_task'] in available_tasks:
                return belief['current_task']
            else:
                # 当前任务不可用，从可用任务中选择最可能的
                if len(available_tasks) > 0 and belief['task_preference']['total_observations'] > 0:
                    # 获取可用任务的偏好分数
                    task_scores = np.array([belief['task_preference']['alpha'][task] for task in available_tasks])
                    if np.sum(task_scores) > 0:
                        # 选择得分最高的任务
                        best_idx = np.argmax(task_scores)
                        return available_tasks[best_idx]
                return None
                
        # 返回当前估计的任务
        return belief['current_task']
    
    def reset_beliefs(self):
        """
        重置所有信念状态（新episode开始时调用），但保留关键历史信息
        """
        # 保存旧的信念系统，用于后续恢复
        old_beliefs = {}
        for neighbor_id, belief in self.neighbor_beliefs.items():
            old_beliefs[neighbor_id] = {
                'position_history': belief.get('position_history', [])[-30:] if len(belief.get('position_history', [])) > 0 else [],
                'action_history': belief.get('action_history', [])[-50:] if len(belief.get('action_history', [])) > 0 else [],
                'task_history': belief.get('task_history', [])[-20:] if len(belief.get('task_history', [])) > 0 else [],
                'task_preference': belief.get('task_preference', {'alpha': np.ones(self.action_dim), 'total_observations': 0}).copy(),
                'current_task': belief.get('current_task', None),
                'confidence': belief.get('confidence', 0.5),
                'task_position_model': belief.get('task_position_model', {})
            }
        
        # 重置当前时间
        self.current_time = 0.0
        
        # 对每个邻居重建信念
        for neighbor_id in self.neighbor_beliefs:
            old_data = old_beliefs.get(neighbor_id, {})
            
            # 创建新的信念
            new_belief = self._create_initial_belief()
            
            # 恢复历史数据
            new_belief['position_history'] = old_data.get('position_history', [])
            new_belief['action_history'] = old_data.get('action_history', [])
            new_belief['task_history'] = old_data.get('task_history', [])
            
            # 恢复任务偏好（保留95%）
            old_alpha = old_data.get('task_preference', {}).get('alpha', np.ones(self.action_dim))
            old_observations = old_data.get('task_preference', {}).get('total_observations', 0)
            new_belief['task_preference']['alpha'] = old_alpha * 0.95
            new_belief['task_preference']['total_observations'] = max(10.0, old_observations * 0.95)
            
            # 恢复当前任务和置信度
            new_belief['current_task'] = old_data.get('current_task')
            new_belief['confidence'] = max(0.5, old_data.get('confidence', 0.5) * 0.8)
            
            # 恢复任务-位置模型（保留80%）
            for task_id, model in old_data.get('task_position_model', {}).items():
                if 'mean' in model and 'covariance' in model:
                    # 增加不确定性
                    new_covariance = model['covariance'] * 1.2
                    
                    new_belief['task_position_model'][task_id] = {
                        'positions': model.get('positions', [])[-20:],
                        'mean': model['mean'],
                        'covariance': new_covariance
                    }
            
            # 更新信念
            self.neighbor_beliefs[neighbor_id] = new_belief
    
    # def update_task_locations(self, task_locations):
    #     """
    #     更新任务位置信息
        
    #     Args:
    #         task_locations: 任务位置列表，格式为[(x1,y1), (x2,y2), ...]
    #     """
    #     self.task_locations = task_locations
    
    # def update_time(self, current_time):
    #     """
    #     更新当前时间
        
    #     Args:
    #         current_time: 当前时间
    #     """
    #     self.current_time = current_time