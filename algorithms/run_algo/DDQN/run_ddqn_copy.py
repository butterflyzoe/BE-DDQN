# run_ddrqn.py
import os
import sys
import random
import numpy as np
import torch
from datetime import datetime
from unittest import TestResult

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(project_root)

from experiments.trainer import Trainer
from config.config import Config   # 你应该准备一个 config 文件
from environment.uav_env import UAVEnvironment
from algorithms.be_dqn_family.agents_algorithm import MA_DDQNAlgorithm

def set_random_seed(seed=42):
    """
    设置所有随机种子以确保实验可重复性
    
    Args:
        seed: 随机种子值，默认为42
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 如果使用CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保CUDA操作的确定性
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # 设置环境变量以确保更好的可重复性
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"🎲 随机种子已设置为: {seed}")

def main():
    # 0. 设置随机种子（确保实验可重复性）
    RANDOM_SEED = 420  # 可以修改这个值来尝试不同的随机种子
    set_random_seed(RANDOM_SEED)
    
    # 1. 加载配置
    config = Config()
    
    # 优化训练配置
    config.MAX_EPISODES = 20000
    config.MAX_STEPS_PER_EPISODE = 400
    config.ENABLE_COMMUNICATION = False
    print(f"🚀 优化训练: {config.MAX_EPISODES} 个episode, 每个episode最多 {config.MAX_STEPS_PER_EPISODE} 步")

    # 2. 初始化环境
    env = UAVEnvironment(config)

    # 3. 初始化算法
    algorithm = MA_DDQNAlgorithm(config)

    # 4. 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 5. 创建 Trainer
    trainer = Trainer(
        algorithm=algorithm,
        environment=env,
        config=config,
        # experiment_name=f"DDQN-UAV_{timestamp}",
        save_dir=os.path.join("918-15-runs", "DDQN", f"{timestamp}-{RANDOM_SEED}")
    )

    # 6. 开始训练
    summary = trainer.train()

    print("训练完成，总结如下：")
    print(summary)

if __name__ == "__main__":
    main()
