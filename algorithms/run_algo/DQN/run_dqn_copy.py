# run_ddrqn.py
import os
import sys
from datetime import datetime
from unittest import TestResult

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(project_root)

from experiments.trainer import Trainer
from config.config import Config   # 你应该准备一个 config 文件
from environment.uav_env import UAVEnvironment
from algorithms.be_dqn_family.agents_algorithm import MA_DQNAlgorithm

def main():
    # 1. 加载配置
    config = Config()
    
    # 优化训练配置
    config.MAX_EPISODES = 5000
    config.MAX_STEPS_PER_EPISODE = 1000
    config.ENABLE_COMMUNICATION = False
    print(f"🚀 优化训练: {config.MAX_EPISODES} 个episode, 每个episode最多 {config.MAX_STEPS_PER_EPISODE} 步")

    # 2. 初始化环境
    env = UAVEnvironment(config)

    # 3. 初始化算法
    algorithm = MA_DQNAlgorithm(config)

    # 4. 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 5. 创建 Trainer
    trainer = Trainer(
        algorithm=algorithm,
        environment=env,
        config=config,
        experiment_name=f"DQN-UAV_{timestamp}",
        save_dir=os.path.join("runs", "DQN", timestamp)
    )

    # 6. 开始训练
    summary = trainer.train()

    print("训练完成，总结如下：")
    print(summary)

if __name__ == "__main__":
    main()
