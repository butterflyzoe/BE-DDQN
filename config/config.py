"""
@Time    : 2025/7/3 13:44
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : config.py
"""
import os
import torch


class Config:
    """统一配置类 - 改进版本"""

    def __init__(self):
        # ===== 环境配置 =====
        self.MAP_SIZE = (1000, 1000)
        self.N_UAVS = 4  # 减少UAV数量提高训练速度
        self.N_TASKS = 40  # 减少任务数量提高训练速度
        self.MAX_STEPS_PER_EPISODE = 1000  # 大幅减少步数提高训练速度

        # UAV物理参数
        self.FLIGHT_SPEED = 25.0
        self.TASK_REACH_THRESHOLD = 8.0
        self.POSITION_TOLERANCE = 8.0  # SMDP: 位置容差
        self.INITIAL_BATTERY = 5000  # 恢复到合理的初始电池容量
        self.ENERGY_SCALE = 0.01  # 能耗缩放因子 - 恢复到合理水平

        # ===== 实验控制开关 =====
        self.ENABLE_COMMUNICATION = True  # 是否启用通信功能
        self.COMMUNICATION_FAILURE_RATE = 0
        self.ENABLE_BAYESIAN = True  # 是否启用贝叶斯信念系统
        
        # ===== 算法通用配置 =====
        self.GAMMA = 0.95

        # ===== 训练配置 =====
        self.MAX_EPISODES = 2000
        self.SAVE_MODEL_FREQUENCY = 4000
        self.LOG_FREQUENCY = 5

        # 设备配置
        self.DEVICE = torch.device("cpu")  # 默认CPU，通过参数覆盖

        # ===== 能耗模型参数 =====
        self.V_TIP = 120.0  # 桨叶尖速度 m/s
        self.V_0 = 4.03  # 悬停时平均诱导速度 m/s
        self.D_0 = 0.6  # 机身阻力比
        self.S = 0.05  # 旋翼实度
        self.RHO = 1.225  # 空气密度 kg/m³
        self.A = 0.503  # 旋翼圆盘面积 m²
        self.P_0 = 79.0  # 桨叶轮廓功率常数
        self.P_1 = 88.63  # 悬停诱导功率常数
        self.C_D = 0.012  # 轮廓阻力系数
        self.OMEGA = 40.0  # 桨叶角速度 rad/s
        self.R = 0.4  # 旋翼半径 m
        self.K = 0.1  # 诱导功率增量相关因子
        self.W = 20.0  # UAV重量 N
        self.P_COMM = 5.0  # 通信功率 W

    def _init_compatibility_attributes(self):
        """初始化兼容性属性"""
        # 添加STATE_DIM兼容性属性
        self.STATE_DIM = self.STATE_DIM_WITH_COMM  # 默认使用BE-DDQN版本

        # 强制确保COMMUNICATION_FAILURE_RATE存在
        if not hasattr(self, 'COMMUNICATION_FAILURE_RATE'):
            self.COMMUNICATION_FAILURE_RATE = 0

    @property
    def STATE_DIM_NO_COMM(self):
        """无通信版本的状态维度"""
        # 自身状态：位置(2) + 电量(1) + 当前任务(1) = 4维
        # 任务状态：位置(2) + 数据量(1) + 优先级(1) + 完成状态(1) = 5维/任务
        return 3 + self.N_TASKS * 5  # 自身状态 + 任务状态


    @property
    def STATE_DIM_WITH_COMM(self):
        """有通信版本的状态维度"""
        # 基础状态维度（自身状态 + 任务状态）
        # x, y, battery (3维) + 任务状态：x, y, data_size, priority, completed (5维 * 40任务)
        base_dim = 3 + self.N_TASKS * 5
        # 通信维度：其他UAV的历史记录 
        # build_neighbor_pooled_feature返回12维：[task_feats(4) + pos(2)] * 2 (last + mean)
        comm_dim = (self.N_UAVS - 1) * 12
        return base_dim + comm_dim

    @property
    def ACTION_DIM(self):
        """SMDP动作维度：任务选择(0到N_TASKS-1)"""
        return self.N_TASKS + 2

    def set_device(self, device_name: str):
        """设置计算设备"""
        if device_name == 'mps' and torch.backends.mps.is_available():
            self.DEVICE = torch.device('mps')
            print(f"✅ 使用MPS设备: {self.DEVICE}")
        elif device_name == 'cuda' and torch.cuda.is_available():
            self.DEVICE = torch.device('cuda')
            print(f"✅ 使用CUDA设备: {self.DEVICE}")
        else:
            self.DEVICE = torch.device('cpu')
            print(f"✅ 使用CPU设备: {self.DEVICE}")

        return self.DEVICE

    def get(self, key, default=None):
        """获取配置属性（兼容字典接口）"""
        return getattr(self, key, default)
    
    def set_scenario(self, n_uavs: int, n_tasks: int):
        """
        设置场景参数

        Args:
            n_uavs: UAV数量
            n_tasks: 任务数量
        """
        self.N_UAVS = n_uavs
        self.N_TASKS = n_tasks

        # 默认使用有通信版本的STATE_DIM
        self.STATE_DIM = self.STATE_DIM_WITH_COMM

        print(f"🔧 场景配置: {n_uavs} UAVs, {n_tasks} 任务")
        print(f"   地图大小: {self.MAP_SIZE}")
        print(f"   飞行速度: {self.FLIGHT_SPEED}")
        print(f"   最大步数: {self.MAX_STEPS_PER_EPISODE}")
        print(f"   状态维度 (有通信): {self.STATE_DIM_WITH_COMM}")
        print(f"   状态维度 (无通信): {self.STATE_DIM_NO_COMM}")
        print(f"   动作维度: {self.ACTION_DIM}")
        print(f"   STATE_DIM: {self.STATE_DIM}")

    def set_algorithm_state_dim(self, algorithm_name: str):
        """
        根据算法类型设置STATE_DIM

        Args:
            algorithm_name: 算法名称
        """
        if algorithm_name in ['Independent-DDQN', 'Independent-DQN', 'MAPPO']:
            # Independent算法和MAPPO使用无通信版本（分布式部分观测）
            self.STATE_DIM = self.STATE_DIM_NO_COMM
            print(f"🔧 算法 {algorithm_name}: STATE_DIM = {self.STATE_DIM} (无通信)")
        else:
            # MADDPG和QMIX使用理想通信，有完整的状态空间
            self.STATE_DIM = self.STATE_DIM_WITH_COMM
            print(f"🔧 算法 {algorithm_name}: STATE_DIM = {self.STATE_DIM} (有通信)")

    def _override_from_environment(self):
        """从环境变量覆盖配置"""
        # BE-DQN参数覆盖
        if 'LEARNING_RATE' in os.environ:
            lr = float(os.environ['LEARNING_RATE'])
            self.BEDQN_LEARNING_RATE = lr
            self.BEDDQN_LEARNING_RATE = lr
            print(f"🔧 环境变量覆盖 LEARNING_RATE: {lr}")

        if 'BATCH_SIZE' in os.environ:
            bs = int(os.environ['BATCH_SIZE'])
            self.BEDQN_BATCH_SIZE = bs
            self.BEDDQN_BATCH_SIZE = bs
            print(f"🔧 环境变量覆盖 BATCH_SIZE: {bs}")

        if 'BUFFER_SIZE' in os.environ:
            buf = int(os.environ['BUFFER_SIZE'])
            self.BEDQN_REPLAY_BUFFER_SIZE = buf
            self.BEDDQN_REPLAY_BUFFER_SIZE = buf
            print(f"🔧 环境变量覆盖 BUFFER_SIZE: {buf}")

        if 'TARGET_UPDATE_FREQ' in os.environ:
            freq = int(os.environ['TARGET_UPDATE_FREQ'])
            self.BEDQN_TARGET_UPDATE_FREQUENCY = freq
            self.BEDDQN_TARGET_UPDATE_FREQUENCY = freq
            print(f"🔧 环境变量覆盖 TARGET_UPDATE_FREQ: {freq}")

        if 'EPSILON_DECAY' in os.environ:
            decay = float(os.environ['EPSILON_DECAY'])
            self.BEDQN_EPSILON_DECAY = decay
            self.BEDDQN_EPSILON_DECAY = decay
            print(f"🔧 环境变量覆盖 EPSILON_DECAY: {decay}")

        # 环境参数覆盖
        if 'COMM_FAILURE_RATE' in os.environ:
            rate = float(os.environ['COMM_FAILURE_RATE'])
            self.COMMUNICATION_FAILURE_RATE = rate
            print(f"🔧 环境变量覆盖 COMM_FAILURE_RATE: {rate}")

        if 'MAP_SIZE' in os.environ:
            size = int(os.environ['MAP_SIZE'])
            self.MAP_SIZE = (size, size)
            print(f"🔧 环境变量覆盖 MAP_SIZE: ({size}, {size})")

        # 训练参数覆盖
        if 'MAX_EPISODES' in os.environ:
            episodes = int(os.environ['MAX_EPISODES'])
            self.MAX_EPISODES = episodes
            print(f"🔧 环境变量覆盖 MAX_EPISODES: {episodes}")

        if 'SAVE_FREQ' in os.environ:
            freq = int(os.environ['SAVE_FREQ'])
            self.SAVE_MODEL_FREQUENCY = freq
            print(f"🔧 环境变量覆盖 SAVE_FREQ: {freq}")

    def get_algorithm_config(self, algorithm_name: str = None) -> dict:
        """获取特定算法的配置"""
        # 如果没有指定算法名，尝试从当前配置获取
        if algorithm_name is None:
            algorithm_name = getattr(self, 'ALGORITHM_TYPE', 'DDRQN')
            
        if algorithm_name == 'DQN' or algorithm_name == 'MA_DQN':
            return {
                'learning_rate': 1e-4,  # 进一步降低学习率提高稳定性
                'gamma': 0.95,  # 提高折扣因子
                'epsilon_start': 1.0,
                'epsilon_min': 0.05,  # 降低最小探索率
                'epsilon_decay': 0.9998,  # 进一步减缓探索衰减
                'replay_buffer_size': 50000,
                'batch_size': 64,  # 减小批次大小提高稳定性
                'train_every_steps': 4,
                'target_update_freq': 500,  # 增加目标网络更新频率
                'min_buffer_size': 3000,  # 增加最小缓冲区大小
                'hidden_dim': 512,  # 适中的网络大小
                'tau': 0.005
            }
        elif algorithm_name == 'DDQN' or algorithm_name == 'MA_DDQN':
            return {
                'learning_rate': 3e-4,
                'gamma': 0.95,
                'epsilon_start': 1.0,
                'epsilon_min': 0.01,
                'epsilon_decay': 0.9995,   # 慢衰减，更多探索
                'replay_buffer_size': 50000,
                'batch_size': 64,
                'train_every_steps': 4,
                # 'min_buffer_size': 2000,
                'hidden_dim': 128,
                'tau': 0.005,
                'per_alpha': 0.6,
                'per_beta_start': 0.4,
                'per_beta_end': 1.0,
                'per_beta_anneal_steps': 50000,
                'grad_clip': 10.0
            }
        elif algorithm_name == 'DRQN' or algorithm_name == 'MA_DRQN':
            return {
                'learning_rate': 2e-4,
                'gamma': 0.99,
                'epsilon_start': 1.0,
                'epsilon_min': 0.01,
                'epsilon_decay': 0.9995,
                'replay_buffer_size': 30000,
                'batch_size': 32,
                'train_every_steps': 4,
                'target_update_freq': 1000,
                'min_buffer_size': 1000,
                'hidden_dim': 128,
                'gru_hidden': 64,
                'sequence_length': 8,
                'tau': 0.005
            }
        elif algorithm_name == 'DDRQN' or algorithm_name == 'MA_DDRQN':
            return {
                'learning_rate': 3e-4,  # 降低学习率提高稳定性
                'gamma': 0.95,
                'epsilon_start': 1.0,
                'epsilon_min': 0.01,  # 提高最小探索率
                'epsilon_decay': 0.9995,  # 大幅减缓探索衰减
                'replay_buffer_size': 50000,
                'batch_size': 64,
                'train_every_steps': 4,  # 减少训练频率
                'target_update_freq': 500,  # 增加目标网络更新频率
                'min_buffer_size': 1000,  # 增加最小缓冲区大小
                'hidden_dim': 128,
                'gru_hidden': 64,
                'sequence_length': 4,  # 增加序列长度
                'tau': 0.005
            }
        else:
            return {}

    def set_experiment_mode(self, mode: str):
        # 这个是后来新加的，有点意思
        """
        设置实验模式
        
        Args:
            mode: 实验模式
                - 'full': 完整BE-DDQN（通信+贝叶斯）
                - 'no_communication': 无通信的BE-DDQN
                - 'no_bayesian': 有通信但无贝叶斯的BE-DDQN
                - 'baseline': 无通信无贝叶斯（类似Independent算法）
        """
        if mode == 'communication_and_bayesian':
            self.enable_communication = True
            self.enable_bayesian_belief = True
        elif mode == 'no_communication':
            self.enable_communication = False
            self.enable_bayesian_belief = False
        elif mode == 'communication_but_no_bayesian':
            self.enable_communication = True
            self.enable_bayesian_belief = False
        else:
            raise ValueError(f"Unknown experiment mode: {mode}")
    
    @classmethod
    def get_config_dict(cls):
        """获取配置字典，用于保存"""
        config_dict = {}
        for attr in dir(cls):
            if not attr.startswith('_') and not callable(getattr(cls, attr)):
                value = getattr(cls, attr)
                if not isinstance(value, type):
                    config_dict[attr] = value
        return config_dict


# 预定义的场景配置
class ScenarioConfigs:
    """预定义场景配置"""

    @staticmethod
    def small_scale():
        """小规模场景：2 UAVs, 20 任务"""
        config = Config()
        config.set_scenario(2, 20)
        return config

    @staticmethod
    def medium_scale():
        """中规模场景：4 UAVs, 40 任务（默认）"""
        config = Config()
        config.set_scenario(4, 40)
        return config

    @staticmethod
    def large_scale():
        """大规模场景：6 UAVs, 60 任务"""
        config = Config()
        config.set_scenario(6, 60)
        return config

    @staticmethod
    def custom_scale(n_uavs: int, n_tasks: int):
        """自定义场景"""
        config = Config()
        config.set_scenario(n_uavs, n_tasks)
        return config