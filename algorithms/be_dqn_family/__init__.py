"""
@Time    : 2025/7/3 14:05
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : __init__.py
"""
#!/usr/bin/env python3
"""
algorithms/be_ddqn/__init__.py
BE-DQN算法模块初始化
"""

import os
import sys

# 确保能找到父级模块
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)  # algorithms目录
project_root = os.path.dirname(parent_dir)  # 项目根目录

if project_root not in sys.path:
    sys.path.insert(0, project_root)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from .belief_system import BeliefSystem
from .dqn_network import DQNNetwork
from .agents_algorithm import MA_DQNAlgorithm, MA_DDQNAlgorithm, MA_DRQNAlgorithm, MA_DDRQNAlgorithm
from .agent import DQNAgent, DDQNAgent, DRQNAgent, DDRQNAgent

__all__ = ['BeliefSystem', 'DQNNetwork', 'MA_DQNAlgorithm', 'MA_DDQNAlgorithm', 'MA_DRQNAlgorithm', 'MA_DDRQNAlgorithm', 'DQNAgent', 'DDQNAgent', 'DRQNAgent', 'DDRQNAgent']