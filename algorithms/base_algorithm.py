"""
@Time    : 2025/7/3 13:48
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : base_algorithm.py
"""
# !/usr/bin/env python3
"""
algorithms/base_algorithm.py
算法基类 - 所有算法都要继承这个类
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple


class BaseAlgorithm(ABC):
    """
    算法基类

    所有多智能体算法都必须继承这个类并实现抽象方法
    这确保了所有算法都有统一的接口，便于训练器调用和算法对比
    """

    def __init__(self, config: Any):
        """
        初始化算法

        Args:
            config: 配置对象
        """
        self.config = config
        self.name = self.__class__.__name__
        self.episode_count = 0

    @abstractmethod
    def select_actions(self, observations: List[Dict]) -> List[int]:
        """
        选择动作 - 所有算法必须实现

        Args:
            observations: 所有智能体的观测列表
                每个观测包含：
                - position: UAV位置 (x, y)
                - battery: 电量
                - current_task: 当前任务ID
                - task_progress: 任务进度
                - task_positions: 所有任务位置
                - completed_tasks: 已完成任务集合
                - communication_results: 通信结果

        Returns:
            actions: 所有智能体的动作列表
                每个动作是0-41的整数：
                - 0-39: SELECT_TASK_X (选择任务X)
                - 40: CONTINUE_CURRENT (继续当前任务)
                - 41: WAIT (等待)
        """
        pass

    @abstractmethod
    def update(self, experiences: List[Tuple]) -> Dict[str, float]:
        """
        更新算法 - 所有算法必须实现

        Args:
            experiences: 所有智能体的经验列表
                每个经验是 (state, action, reward, next_state, done) 元组

        Returns:
            training_metrics: 训练指标字典
                例如: {'loss': 0.123, 'epsilon': 0.456, ...}
        """
        pass

    @abstractmethod
    def save_models(self, save_path: str):
        """
        保存模型 - 所有算法必须实现

        Args:
            save_path: 保存路径（目录）
        """
        pass

    @abstractmethod
    def load_models(self, load_path: str):
        """
        加载模型 - 所有算法必须实现

        Args:
            load_path: 加载路径（目录）
        """
        pass

    def reset_episode(self):
        """
        Episode重置时调用 - 可选实现

        有些算法可能需要在每个episode开始时重置某些状态
        例如：重置信念系统、清空某些缓存等
        """
        self.episode_count += 1

    def get_training_info(self) -> Dict[str, Any]:
        """
        获取训练信息 - 可选实现

        Returns:
            info: 训练信息字典
                例如: {'epsilon': 0.1, 'learning_rate': 0.001, ...}
        """
        return {
            'algorithm': self.name,
            'episode_count': self.episode_count
        }

    def set_training_mode(self, training: bool):
        """
        设置训练/评估模式 - 可选实现

        Args:
            training: 是否为训练模式
        """
        pass

    def get_action_masks(self, observations: List[Dict]) -> List[List[bool]]:
        """
        获取动作掩码 - 可选实现

        为每个智能体生成有效动作掩码，避免选择无效动作

        Args:
            observations: 观测列表

        Returns:
            masks: 动作掩码列表，每个掩码是长度为ACTION_DIM的布尔列表
        """
        # 默认实现：所有动作都有效
        n_agents = len(observations)
        action_dim = self.config.ACTION_DIM
        return [[True] * action_dim for _ in range(n_agents)]

    def get_algorithm_config(self) -> Dict[str, Any]:
        """
        获取算法特定配置 - 可选实现

        Returns:
            config: 算法配置字典
        """
        return {}


class BaseMultiAgentAlgorithm(BaseAlgorithm):
    """
    多智能体算法基类

    为多智能体算法提供一些通用功能
    """

    def __init__(self, config: Any):
        super().__init__(config)
        self.n_agents = config.N_UAVS
        self.agents = []  # 智能体列表

    def get_global_state(self, observations: List[Dict]) -> Dict:
        """
        构造全局状态 - 用于centralized训练的算法

        Args:
            observations: 所有智能体的观测

        Returns:
            global_state: 全局状态字典
        """
        global_state = {
            'n_agents': self.n_agents,
            'all_positions': [obs['position'] for obs in observations],
            'all_batteries': [obs['battery'] for obs in observations],
            'all_current_tasks': [obs.get('current_task', None) for obs in observations],
            'completed_tasks': observations[0]['completed_tasks'],  # 所有智能体看到的完成任务相同
            'task_positions': observations[0]['task_positions']
        }
        return global_state

    def update_communication_results(self, observations: List[Dict]):
        """
        更新通信结果 - 用于有信念系统的算法

        Args:
            observations: 包含通信结果的观测
        """
        pass


class IndependentLearningAlgorithm(BaseMultiAgentAlgorithm):
    """
    独立学习算法基类

    每个智能体独立学习，适用于DQN、A3C等算法
    """

    def __init__(self, config: Any):
        super().__init__(config)
        # 子类需要设置agent_class，然后调用_create_agents
        self.agent_class = None
        
    def _create_agents(self, state_dim: int, action_dim: int, device):
        """创建所有智能体"""
        if self.agent_class is None:
            raise NotImplementedError("子类必须设置agent_class")
            
        self.agents = []
        for i in range(self.n_agents):
            agent = self.create_agent(i, state_dim, action_dim, self.config, device)
            self.agents.append(agent)
    
    def create_agent(self, agent_id: int, state_dim: int, action_dim: int, config: Any, device):
        """创建单个智能体 - 子类可以重写"""
        return self.agent_class(agent_id, state_dim, action_dim, config, device)

    def select_actions(self, observations: List[Dict]) -> List[int]:
        """独立选择动作"""
        actions = []
        for i, agent in enumerate(self.agents):
            action = agent.select_action(observations[i])
            actions.append(action)
        return actions

    def update(self, experiences: List[Tuple]) -> Dict[str, float]:
        """独立更新智能体"""
        all_metrics = []

        for i, agent in enumerate(self.agents):
            metrics = agent.update(experiences[i])
            if metrics:
                all_metrics.append(metrics)

        # 聚合指标
        if all_metrics:
            aggregated_metrics = {}
            for key in all_metrics[0].keys():
                aggregated_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
            return aggregated_metrics

        return {}


class CentralizedLearningAlgorithm(BaseMultiAgentAlgorithm):
    """
    集中式学习算法基类

    智能体共享信息进行学习，适用于MADDPG、QMIX等算法
    """

    def __init__(self, config: Any):
        super().__init__(config)
        self.global_memory = None  # 全局经验池

    def update_global_memory(self, experiences: List[Tuple]):
        """更新全局经验池"""
        # 子类具体实现
        pass


# 用于注册和创建算法的工厂函数
ALGORITHM_REGISTRY = {}


def register_algorithm(name: str):
    """算法注册装饰器"""

    def decorator(cls):
        ALGORITHM_REGISTRY[name] = cls
        return cls

    return decorator


def create_algorithm(name: str, config: Any) -> BaseAlgorithm:
    """
    创建算法实例

    Args:
        name: 算法名称
        config: 配置对象

    Returns:
        algorithm: 算法实例
    """
    if name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm: {name}. Available: {list(ALGORITHM_REGISTRY.keys())}")

    algorithm_class = ALGORITHM_REGISTRY[name]
    return algorithm_class(config)


def get_available_algorithms() -> List[str]:
    """获取可用算法列表"""
    return list(ALGORITHM_REGISTRY.keys())