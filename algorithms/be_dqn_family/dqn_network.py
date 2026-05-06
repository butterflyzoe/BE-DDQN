"""
@Time    : 2025/7/3 13:49
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : dqn_network.py
"""
# !/usr/bin/env python3
"""
algorithms/be_dqn/dqn_network.py
DQN网络实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DQNNetwork(nn.Module):
    """
    DQN网络

    传统的深度Q网络，不使用LSTM
    因为状态已经包含了历史信念信息，狄利克雷分布本身就捕获了历史模式
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = None):
        """
        初始化DQN网络

        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度列表
        """
        super(DQNNetwork, self).__init__()

        # if hidden_dims is None:
        #     hidden_dims = [512, 256, 128]

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 构建网络层
        layers = []
        input_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)  # 轻微dropout防止过拟合
            ])
            input_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(input_dim, action_dim))

        self.network = nn.Sequential(*layers)

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """初始化网络权重"""
        if isinstance(module, nn.Linear):
            # Xavier初始化
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, state):
        """
        前向传播

        Args:
            state: 状态张量 [batch_size, state_dim] 或 [state_dim]

        Returns:
            q_values: Q值张量 [batch_size, action_dim] 或 [action_dim]
        """
        return self.network(state)

    def get_q_values(self, state):
        """
        获取Q值（eval模式）

        Args:
            state: 状态（numpy数组或tensor）

        Returns:
            q_values: Q值（numpy数组）
        """
        self.eval()

        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)

        if state.dim() == 1:
            state = state.unsqueeze(0)

        with torch.no_grad():
            q_values = self.forward(state)

        return q_values.cpu().numpy()

    def get_action(self, state, epsilon=0.0):
        """
        获取动作（epsilon-greedy）

        Args:
            state: 状态
            epsilon: 探索率

        Returns:
            action: 选择的动作
        """
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim)
        else:
            q_values = self.get_q_values(state)
            return np.argmax(q_values[0])


class DuellingDQNNetwork(nn.Module):
    """
    Duelling DQN网络

    分离状态价值和动作优势的计算
    在某些情况下可能有更好的性能
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = None):
        """
        初始化Duelling DQN网络

        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度列表
        """
        super(DuellingDQNNetwork, self).__init__()

        if hidden_dims is None:
            hidden_dims = [512, 256]

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 共享特征提取层
        self.feature_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # 状态价值流
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        # 动作优势流
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """初始化网络权重"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, state):
        """
        前向传播

        Args:
            state: 状态张量

        Returns:
            q_values: Q值张量
        """
        # 特征提取
        features = self.feature_layers(state)

        # 状态价值
        value = self.value_stream(features)

        # 动作优势
        advantage = self.advantage_stream(features)

        # 组合成Q值：Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)

        return q_values


class NoisyLinear(nn.Module):
    """
    带噪声的线性层
    用于NoisyNet，可以替代epsilon-greedy探索
    """

    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        """
        初始化噪声线性层

        Args:
            in_features: 输入特征数
            out_features: 输出特征数
            sigma_init: 噪声初始化标准差
        """
        super(NoisyLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        # 可学习的权重和偏置
        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))

        # 噪声缓冲区
        self.register_buffer('weight_epsilon', torch.FloatTensor(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.FloatTensor(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        """重置参数"""
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init / np.sqrt(self.out_features))

    def reset_noise(self):
        """重置噪声"""
        epsilon_in = self.scale_noise(self.in_features)
        epsilon_out = self.scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def scale_noise(self, size: int):
        """生成缩放噪声"""
        x = torch.randn(size)
        return x.sign().mul(x.abs().sqrt())

    def forward(self, input):
        """前向传播"""
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(input, weight, bias)


class NoisyDQNNetwork(nn.Module):
    """
    带噪声的DQN网络
    使用NoisyNet进行探索，不需要epsilon-greedy
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dims: list = None):
        """
        初始化噪声DQN网络

        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度列表
        """
        super(NoisyDQNNetwork, self).__init__()

        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 前面的层使用普通线性层
        self.fc1 = nn.Linear(state_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])

        # 后面的层使用噪声线性层
        self.noisy_fc3 = NoisyLinear(hidden_dims[1], hidden_dims[2])
        self.noisy_fc4 = NoisyLinear(hidden_dims[2], action_dim)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, state):
        """前向传播"""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.noisy_fc3(x))
        return self.noisy_fc4(x)

    def reset_noise(self):
        """重置噪声"""
        self.noisy_fc3.reset_noise()
        self.noisy_fc4.reset_noise()


class EnhancedDRQNNetwork(nn.Module):
    """
    Enhanced DRQN网络 - 集成GRU记忆机制（简化版本）
    
    特性:
    - GRU层处理时序信息 (DRQN)
    - 直接Q值输出，移除Dueling架构以提升训练速度
    - 支持序列输入和隐状态管理
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, gru_hidden: int = 128):
        """
        初始化Enhanced-DRQN网络
        
        Args:
            state_dim: 状态维度 (133)
            action_dim: 动作维度 (43)
            hidden_dim: 编码层隐藏维度 (256)       -》减半
            gru_hidden: GRU隐藏状态维度 (128)      -》减半
        """
        super(EnhancedDRQNNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.gru_hidden = gru_hidden
        
        # 状态编码层 (对应设计文档中的FC(133→256)→ReLU→FC(256→256)→ReLU)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),      # FC(133 → 256)
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim),     # FC(256 → 256)
            # nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # GRU层处理序列信息 (DRQN的核心)
        self.gru = nn.GRU(hidden_dim, gru_hidden, batch_first=True)
        
        # Q值输出层（直接从GRU输出到Q值，移除Dueling架构）
        self.q_head = nn.Linear(gru_hidden, action_dim)
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """初始化网络权重"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.GRU):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
    
    def forward(self, state_sequence, hidden_state=None):
        """
        前向传播
        
        Args:
            state_sequence: 状态序列 [batch_size, seq_len, state_dim] 或 [seq_len, state_dim]
            hidden_state: GRU隐状态 [1, batch_size, gru_hidden] 或 None
        
        Returns:
            q_values: Q值 [batch_size, seq_len, action_dim] 或 [seq_len, action_dim]
            new_hidden: 新的隐状态 [1, batch_size, gru_hidden]
        """
        # 处理输入维度
        if state_sequence.dim() == 2:
            # 单个序列: [seq_len, state_dim] -> [1, seq_len, state_dim]
            state_sequence = state_sequence.unsqueeze(0)
            squeeze_batch = True
        else:
            squeeze_batch = False
        
        batch_size, seq_len, _ = state_sequence.shape
        
        # 编码状态序列: [batch_size, seq_len, state_dim] -> [batch_size, seq_len, hidden_dim]
        encoded = self.state_encoder(state_sequence)
        
        # GRU处理时序信息: [batch_size, seq_len, hidden_dim] -> [batch_size, seq_len, gru_hidden]
        gru_out, new_hidden = self.gru(encoded, hidden_state)
        
        # 直接计算Q值: [batch_size, seq_len, gru_hidden] -> [batch_size, seq_len, action_dim]
        q_values = self.q_head(gru_out)
        
        # 如果输入是单个序列，压缩batch维度
        if squeeze_batch:
            q_values = q_values.squeeze(0)  # [seq_len, action_dim]
        
        return q_values, new_hidden
    
    def get_q_values(self, state, hidden_state=None):
        """
        获取Q值（eval模式）
        
        Args:
            state: 状态（numpy数组或tensor）
            hidden_state: 隐状态
        
        Returns:
            q_values: Q值（numpy数组）
            new_hidden: 新隐状态
        """
        self.eval()
        
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state)
        
        # 确保是序列格式: [seq_len, state_dim]
        if state.dim() == 1:
            state = state.unsqueeze(0)  # [1, state_dim]
        
        with torch.no_grad():
            q_values, new_hidden = self.forward(state, hidden_state)
            
            # 如果输入是单个状态，返回最后一个时间步的Q值
            if q_values.dim() == 2:
                q_values = q_values[-1]  # [action_dim]
            
            return q_values.cpu().numpy(), new_hidden
    
    def get_action(self, state, hidden_state=None, epsilon=0.0):
        """
        获取动作（包含epsilon-greedy策略）
        
        Args:
            state: 状态
            hidden_state: 隐状态
            epsilon: 探索率
        
        Returns:
            action: 选择的动作
            new_hidden: 新隐状态
        """
        if np.random.random() < epsilon:
            return np.random.randint(self.action_dim), hidden_state
        
        q_values, new_hidden = self.get_q_values(state, hidden_state)
        action = np.argmax(q_values)
        return action, new_hidden
    
    def init_hidden_state(self, batch_size=1):
        """
        初始化隐状态
        
        Args:
            batch_size: 批次大小
        
        Returns:
            hidden_state: 初始化的隐状态 [1, batch_size, gru_hidden]
        """
        return torch.zeros(1, batch_size, self.gru_hidden)


def create_dqn_network(network_type: str, state_dim: int, action_dim: int, **kwargs):
    """
    创建DQN网络的工厂函数

    Args:
        network_type: 网络类型 ('standard', 'dueling', 'noisy', 'enhanced_drqn')
        state_dim: 状态维度
        action_dim: 动作维度
        **kwargs: 其他参数

    Returns:
        DQN网络实例
    """
    if network_type == 'standard':
        return DQNNetwork(state_dim, action_dim, **kwargs)
    elif network_type == 'dueling':
        return DuellingDQNNetwork(state_dim, action_dim, **kwargs)
    elif network_type == 'noisy':
        return NoisyDQNNetwork(state_dim, action_dim, **kwargs)
    elif network_type == 'enhanced_drqn':
        return EnhancedDRQNNetwork(state_dim, action_dim, **kwargs)
    else:
        raise ValueError(f"Unknown network type: {network_type}")