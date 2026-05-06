"""
@Time    : 2025/7/3 13:46
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : __init__.py
"""
#!/usr/bin/env python3
"""
config/__init__.py
配置模块初始化
"""

from .config import Config, ScenarioConfigs

# 创建默认配置实例
default_config = Config()

# 导出常用配置常量
MAP_SIZE = default_config.MAP_SIZE
NUM_UAVS = default_config.N_UAVS
NUM_TASKS = default_config.N_TASKS
MAX_STEPS_PER_EPISODE = default_config.MAX_STEPS_PER_EPISODE
DEVICE = default_config.DEVICE

# 算法配置字典
MA_DQN_CONFIG = default_config.get_algorithm_config('MA_DQN')
MA_DDQN_CONFIG = default_config.get_algorithm_config('MA_DDQN')
MA_DRQN_CONFIG = default_config.get_algorithm_config('MA_DRQN')
MA_DDRQN_CONFIG = default_config.get_algorithm_config('MA_DDRQN')

__all__ = [
    'Config',
    'ScenarioConfigs',
    'default_config',
    'MAP_SIZE',
    'NUM_UAVS', 
    'NUM_TASKS',
    'MAX_STEPS_PER_EPISODE',
    'DEVICE',
    'MA_DQN_CONFIG',
    'MA_DDQN_CONFIG',
    'MA_DRQN_CONFIG',
    'MA_DDRQN_CONFIG'
]