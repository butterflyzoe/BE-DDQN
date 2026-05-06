"""
@Time    : 2025/7/3 13:46
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : __init__.py
"""
from .base_algorithm import BaseAlgorithm, ALGORITHM_REGISTRY, register_algorithm, create_algorithm, \
    get_available_algorithms


def load_algorithms():
    """延迟加载算法以避免导入问题"""
    try:
        # 导入BE-DQN算法
        # from .be_dqn_family.agents_algorithm import MA_DDRQNAlgorithm
        # print("✅ MA_DDRQN algorithm loaded successfully")

        # # 导入BE-DDQN算法
        # from .be_ddqn.be_ddqn_agent import BEDDQNAlgorithm
        # from .be_ddqn.be_ddqn_no_bayesian_agent import BEDDQNNoBayesianAlgorithm
        # print("✅ BE-DDQN algorithm loaded successfully")

        # # 导入Independent-DDQN算法
        # from .independent_ddqn.independent_ddqn_agent import IndependentDDQNAlgorithm
        # print("✅ Independent-DDQN algorithm loaded successfully")

        # # 导入Independent-DQN算法
        # from .independent_dqn.independent_dqn_agent import IndependentDQNAlgorithm
        # print("✅ Independent-DQN algorithm loaded successfully")

        # # 导入MAPPO算法
        # from .mappo.mappo_agent import MAPPOAlgorithm
        # print("✅ MAPPO algorithm loaded successfully")

        # # 导入IPPO算法
        # from .ippo.ippo_agent import IPPOAgent
        # print("✅ IPPO algorithm loaded successfully")

        return True
    except ImportError as e:
        print(f"⚠️ Failed to import algorithms: {e}")
        return False


# 自动加载算法
_algorithms_loaded = load_algorithms()

__all__ = [
    'BaseAlgorithm',
    'ALGORITHM_REGISTRY',
    'register_algorithm',
    'create_algorithm',
    'get_available_algorithms'
]