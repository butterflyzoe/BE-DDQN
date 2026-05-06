#!/usr/bin/env python3
"""
批量贝叶斯DDQN实验脚本
支持同时运行多个种子和多种模式的组合实验
"""

import os
import sys
import random
import numpy as np
import torch
import argparse
from datetime import datetime
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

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

def run_single_experiment(experiment_config):
    """
    运行单个实验
    
    Args:
        experiment_config: 包含实验配置的字典
    
    Returns:
        实验结果摘要
    """
    mode = experiment_config['mode']
    seed = experiment_config['seed']
    episodes = experiment_config['episodes']
    steps = experiment_config['steps']
    failure_rate = experiment_config['failure_rate']
    
    try:
        print(f"🚀 开始实验: 模式={mode}, 种子={seed}")
        
        # 设置随机种子
        set_random_seed(seed)
        
        # 1. 加载配置
        config = Config()
        
        # 根据模式设置配置
        if mode == 'no_comm':
            config.ENABLE_COMMUNICATION = False
            config.ENABLE_BAYESIAN = False
            config.COMMUNICATION_FAILURE_RATE = 0.0
            experiment_mode = "no_comm"
        elif mode == 'comm_no_failure':
            config.ENABLE_COMMUNICATION = True
            config.ENABLE_BAYESIAN = False
            config.COMMUNICATION_FAILURE_RATE = 0.0
            experiment_mode = "comm_no_failure"
        elif mode == 'comm_failure_no_bayesian':
            config.ENABLE_COMMUNICATION = True
            config.ENABLE_BAYESIAN = False
            config.COMMUNICATION_FAILURE_RATE = failure_rate
            experiment_mode = "comm_failure_no_bayesian"
        elif mode == 'comm_failure_bayesian':
            config.ENABLE_COMMUNICATION = True
            config.ENABLE_BAYESIAN = True
            config.COMMUNICATION_FAILURE_RATE = failure_rate
            experiment_mode = "comm_failure_bayesian"
        
        # 设置训练参数
        config.MAX_EPISODES = episodes
        config.MAX_STEPS_PER_EPISODE = steps
        
        # 2. 初始化环境
        env = UAVEnvironment(config)

        # 3. 初始化算法
        algorithm = MA_DDQNAlgorithm(config)

        # 4. 生成时间戳和实验名称
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # todo !!!!!这个地方自己修改保存名称
        experiment_name = os.path.join(f"DDQN_{experiment_mode}_0.6", f"{timestamp}_seed{seed}")
        
        # 5. 创建 Trainer
        trainer = Trainer(
            algorithm=algorithm,
            environment=env,
            config=config,
            experiment_name=experiment_name
        )

        # 6. 开始训练
        summary = trainer.train()
        
        # 7. 返回实验结果
        result = {
            'experiment_name': experiment_name,
            'mode': mode,
            'seed': seed,
            'status': 'completed',
            'summary': summary,
            'config': {
                'experiment_mode': experiment_mode,
                'enable_communication': config.ENABLE_COMMUNICATION,
                'enable_bayesian': config.ENABLE_BAYESIAN,
                'communication_failure_rate': config.COMMUNICATION_FAILURE_RATE,
                'max_episodes': config.MAX_EPISODES,
                'max_steps_per_episode': config.MAX_STEPS_PER_EPISODE
            }
        }
        
        print(f"✅ 实验完成: 模式={mode}, 种子={seed}")
        return result
        
    except Exception as e:
        print(f"❌ 实验失败: 模式={mode}, 种子={seed}, 错误: {str(e)}")
        return {
            'experiment_name': f"FAILED_{mode}_{seed}",
            'mode': mode,
            'seed': seed,
            'status': 'failed',
            'error': str(e)
        }

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='批量多模式DDQN训练脚本')
    parser.add_argument('--modes', type=str, nargs='+', 
                        choices=['no_comm', 'comm_no_failure', 'comm_failure_no_bayesian', 'comm_failure_bayesian'],
                        default=['no_comm', 'comm_no_failure'],
                        help='实验模式列表 (默认: no_comm comm_no_failure)')
    parser.add_argument('--seeds', type=int, nargs='+', 
                        default=None,
                        help='随机种子列表 (如果不指定，将使用--num-experiments参数随机生成)')
    parser.add_argument('--num-experiments', type=int, default=3,
                        help='每个模式运行的实验数量，将随机生成对应数量的种子 (默认: 3)')
    parser.add_argument('--seed-range', type=int, nargs=2, default=[1, 99999],
                        help='随机种子生成范围 [min, max] (默认: 1 99999)')
    parser.add_argument('--episodes', type=int, default=20000,
                        help='训练轮数 (默认: 20000)')
    parser.add_argument('--steps', type=int, default=400,
                        help='每轮最大步数 (默认: 400)')
    parser.add_argument('--failure_rate', type=float, default=0.2,
                        help='通信故障率，仅在有故障模式下生效 (默认: 0.6)')
    parser.add_argument('--max-workers', type=int, default=4,
                        help='最大并行进程数 (默认: 4)')
    parser.add_argument('--sequential', action='store_true',
                        help='顺序执行实验而不是并行执行')
    
    args = parser.parse_args()
    
    # 处理种子生成
    if args.seeds is None:
        # 随机生成种子
        print(f"🎲 随机生成 {args.num_experiments} 个种子 (范围: {args.seed_range[0]}-{args.seed_range[1]})")
        seeds = random.sample(range(args.seed_range[0], args.seed_range[1] + 1), args.num_experiments)
        seeds.sort()  # 排序以便于查看
        print(f"   生成的种子: {seeds}")
    else:
        seeds = args.seeds
        print(f"🔢 使用指定种子: {seeds}")
    
    # 生成所有实验配置的组合
    experiment_configs = []
    for mode in args.modes:
        for seed in seeds:
            experiment_configs.append({
                'mode': mode,
                'seed': seed,
                'episodes': args.episodes,
                'steps': args.steps,
                'failure_rate': args.failure_rate
            })
    
    print(f"📋 计划运行 {len(experiment_configs)} 个实验:")
    for i, config in enumerate(experiment_configs, 1):
        print(f"   {i}. 模式: {config['mode']}, 种子: {config['seed']}")
    
    print(f"\n⚙️  执行设置:")
    print(f"   - 训练轮数: {args.episodes}")
    print(f"   - 每轮步数: {args.steps}")
    print(f"   - 通信故障率: {args.failure_rate}")
    if args.sequential:
        print(f"   - 执行方式: 顺序执行")
    else:
        print(f"   - 执行方式: 并行执行 (最大 {args.max_workers} 个进程)")
    
    # 开始执行实验
    start_time = time.time()
    results = []
    
    if args.sequential:
        # 顺序执行
        print(f"\n🔄 开始顺序执行实验...")
        for i, config in enumerate(experiment_configs, 1):
            print(f"\n--- 执行实验 {i}/{len(experiment_configs)} ---")
            result = run_single_experiment(config)
            results.append(result)
    else:
        # 并行执行
        print(f"\n🔄 开始并行执行实验...")
        with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
            # 提交所有任务
            future_to_config = {executor.submit(run_single_experiment, config): config 
                              for config in experiment_configs}
            
            # 收集结果
            for future in as_completed(future_to_config):
                config = future_to_config[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as exc:
                    print(f'❌ 实验 {config} 产生异常: {exc}')
                    results.append({
                        'mode': config['mode'],
                        'seed': config['seed'],
                        'status': 'failed',
                        'error': str(exc)
                    })
    
    # 计算总耗时
    total_time = time.time() - start_time
    
    # 输出结果摘要
    print(f"\n" + "="*60)
    print(f"🎯 批量实验完成! 总耗时: {total_time:.2f} 秒")
    print(f"="*60)
    
    successful_experiments = [r for r in results if r['status'] == 'completed']
    failed_experiments = [r for r in results if r['status'] == 'failed']
    
    print(f"\n📊 实验结果统计:")
    print(f"   ✅ 成功: {len(successful_experiments)} 个")
    print(f"   ❌ 失败: {len(failed_experiments)} 个")
    print(f"   📈 总计: {len(results)} 个")
    
    if successful_experiments:
        print(f"\n✅ 成功的实验:")
        for result in successful_experiments:
            print(f"   - {result['experiment_name']} (模式: {result['mode']}, 种子: {result['seed']})")
    
    if failed_experiments:
        print(f"\n❌ 失败的实验:")
        for result in failed_experiments:
            print(f"   - 模式: {result['mode']}, 种子: {result['seed']}, 错误: {result.get('error', 'Unknown')}")
    
    print(f"\n🎉 所有实验已完成!")

if __name__ == "__main__":
    main()