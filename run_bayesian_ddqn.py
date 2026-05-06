#!/usr/bin/env python3
"""
贝叶斯DDQN运行脚本
支持通过命令行参数控制贝叶斯信念系统的启用/禁用
"""

import os
import sys
import random
import numpy as np
import torch
import argparse
from datetime import datetime

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from experiments.trainer import Trainer
from config.config import Config
from environment.uav_env import UAVEnvironment
from algorithms.be_dqn_family.agents_algorithm import MA_DDQNAlgorithm

def set_random_seed(seed=42):
    """
    设置随机种子以确保实验可重复性
    
    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"🎲 随机种子设置为: {seed}")

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='多模式DDQN训练脚本')
    parser.add_argument('--mode', type=str, choices=['no_comm', 'comm_no_failure', 'comm_failure_no_bayesian', 'comm_failure_bayesian'], 
                        default='comm_failure_bayesian',
                        help='实验模式: no_comm(无通信), comm_no_failure(有通信无故障), comm_failure_no_bayesian(有通信有故障无贝叶斯), comm_failure_bayesian(有通信有故障有贝叶斯)')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子 (默认: None, 会自动生成一个随机种子)')
    parser.add_argument('--episodes', type=int, default=20000,
                        help='训练轮数 (默认: 20000)')
    parser.add_argument('--steps', type=int, default=400,
                        help='每轮最大步数 (默认: 400)')
    parser.add_argument('--failure-rate', type=float, default=0.6,
                        help='通信故障率，仅在有故障模式下生效 (默认: 0.2)')
    
    args = parser.parse_args()
    
    # 如果没有指定seed，自动生成一个
    if args.seed is None:
        args.seed = random.randint(1, 99999)
    
    # 设置随机种子
    set_random_seed(args.seed)
    
    # 1. 加载配置
    config = Config()
    
    # 根据模式设置配置
    if args.mode == 'no_comm':
        config.ENABLE_COMMUNICATION = False
        config.ENABLE_BAYESIAN = False
        config.COMMUNICATION_FAILURE_RATE = 0.0
        experiment_mode = "no_comm"
        print("模式1: 无通信 (STATE_DIM_NO_COMM)")
    elif args.mode == 'comm_no_failure':
        config.ENABLE_COMMUNICATION = True
        config.ENABLE_BAYESIAN = False
        config.COMMUNICATION_FAILURE_RATE = 0.0
        experiment_mode = "comm_no_failure"
        print("模式2: 有通信无故障无贝叶斯 (STATE_DIM_WITH_COMM, 故障率=0.0)")
    elif args.mode == 'comm_failure_no_bayesian':
        config.ENABLE_COMMUNICATION = True
        config.ENABLE_BAYESIAN = False
        config.COMMUNICATION_FAILURE_RATE = args.failure_rate
        experiment_mode = "comm_failure_no_bayesian"
        print(f"模式3: 有通信有故障无贝叶斯 (STATE_DIM_WITH_COMM, 故障率={args.failure_rate})")
    elif args.mode == 'comm_failure_bayesian':
        config.ENABLE_COMMUNICATION = True
        config.ENABLE_BAYESIAN = True
        config.COMMUNICATION_FAILURE_RATE = args.failure_rate
        experiment_mode = "comm_failure_bayesian"
        print(f"模式4: 有通信有故障有贝叶斯 (STATE_DIM_WITH_COMM, 故障率={args.failure_rate})")
    
    # 设置训练参数
    config.MAX_EPISODES = args.episodes
    config.MAX_STEPS_PER_EPISODE = args.steps
    # 故障率已在模式设置中配置，不再重复设置
    
    print(f"🚀 实验配置:")
    print(f"   - 模式: {experiment_mode}")
    print(f"   - 通信启用: {config.ENABLE_COMMUNICATION}")
    print(f"   - 贝叶斯信念系统: {config.ENABLE_BAYESIAN}")
    print(f"   - 通信失败率: {config.COMMUNICATION_FAILURE_RATE}")
    print(f"   - 训练轮数: {config.MAX_EPISODES}")
    print(f"   - 每轮步数: {config.MAX_STEPS_PER_EPISODE}")

    # 2. 初始化环境
    env = UAVEnvironment(config)

    # 3. 初始化算法
    algorithm = MA_DDQNAlgorithm(config)

    # 4. 生成时间戳和实验名称（分层文件夹结构）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 创建分层结构：DDQN_{experiment_mode}/seed{args.seed}_{timestamp}
    experiment_name = os.path.join(f"DDQN_{experiment_mode}", f"{timestamp}_{args.seed}")
    
    # 5. 创建 Trainer
    trainer = Trainer(
        algorithm=algorithm,
        environment=env,
        config=config,
        experiment_name=experiment_name
    )

    # 6. 开始训练
    print(f"\n🎯 开始训练: {experiment_name}")
    summary = trainer.train()

    print("\n✅ 训练完成，总结如下：")
    print(summary)
    
    # 7. 保存实验配置
    config_summary = {
        'experiment_mode': experiment_mode,
        'enable_communication': config.ENABLE_COMMUNICATION,
        'enable_bayesian': config.ENABLE_BAYESIAN,
        'communication_failure_rate': config.COMMUNICATION_FAILURE_RATE,
        'state_dim': algorithm.agents[0].state_dim,
        'action_dim': algorithm.agents[0].action_dim,
        'random_seed': args.seed,
        'max_episodes': config.MAX_EPISODES,
        'max_steps_per_episode': config.MAX_STEPS_PER_EPISODE
    }
    
    print(f"\n📊 实验配置总结: {config_summary}")

if __name__ == "__main__":
    main()