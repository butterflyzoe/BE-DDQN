"""
@Time    : 2025/7/3 13:49
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : trainer.py
"""
# !/usr/bin/env python3
"""
experiments/trainer.py
通用训练器 - 支持不同算法
"""

import os
import sys
import json
import time
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, List, Any
from tqdm import tqdm
import seaborn as sns
from matplotlib.patches import Circle

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")
    TENSORBOARD_AVAILABLE = False


class Trainer:
    """
    通用训练器

    支持任何继承BaseAlgorithm的算法进行训练
    """

    def __init__(self, algorithm, environment, config, experiment_name: str = None, save_dir: str = None):
        """
        初始化训练器

        Args:
            algorithm: 算法实例（继承BaseAlgorithm）
            environment: 环境实例
            config: 配置对象
            experiment_name: 实验名称
            save_dir: 保存目录（可选，如果不提供则使用默认路径）
        """
        self.algorithm = algorithm
        self.env = environment
        self.config = config
        
        # 通信和贝叶斯功能控制开关
        self.enable_communication = self.config.ENABLE_COMMUNICATION
        self.enable_bayesian = self.config.ENABLE_BAYESIAN

        # 创建实验目录
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if experiment_name:
            self.experiment_name = experiment_name
        else:
            self.experiment_name = f"{algorithm.name}-{self.timestamp}"

        # 使用传入的save_dir或默认路径
        if save_dir:
            self.save_dir = save_dir
        else:
            self.save_dir = os.path.join("runs", self.experiment_name)
            
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "plots"), exist_ok=True)

        # TensorBoard
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(os.path.join(self.save_dir, "tensorboard"))
        else:
            self.writer = None

        # 日志记录
        self.episode_logs = []
        self.training_start_time = None
        self.best_efficiency = float('-inf')
        self.best_completion_rate = 0.0

        # 统计信息
        self.total_episodes = 0
        self.total_steps = 0

    def train(self) -> Dict[str, Any]:
        """
        训练主循环

        Returns:
            training_summary: 训练总结
        """
        print(f"🚀 开始训练 {self.algorithm.name}")
        print(f"📁 保存目录: {self.save_dir}")
        print(f"📊 最大轮数: {self.config.MAX_EPISODES}")
        print("=" * 80)

        self.training_start_time = time.time()

        # 保存配置
        self.save_config()

        try:
            # 训练循环
            for episode in tqdm(range(self.config.MAX_EPISODES), desc="训练进度", disable=False, file=sys.stdout):
                episode_data = self.run_episode(episode)

                # 记录日志
                self.episode_logs.append(episode_data)
                self.total_episodes += 1

                # TensorBoard记录
                if self.writer:
                    self.log_to_tensorboard(episode, episode_data)

                # # 可视化（每100个episode）
                # self.visualize_episode(episode, episode_data)

                # 控制台输出
                if episode % self.config.LOG_FREQUENCY == 0:
                    self.print_progress(episode, episode_data)

                # 保存模型
                if episode % self.config.SAVE_MODEL_FREQUENCY == 0 and episode > 0:
                    self.save_checkpoint(episode)

                # 保存最佳模型
                if episode_data['efficiency'] > self.best_efficiency:
                    self.best_efficiency = episode_data['efficiency']
                    self.save_best_model("best_efficiency")

                if episode_data['completion_rate'] > self.best_completion_rate:
                    self.best_completion_rate = episode_data['completion_rate']
                    self.save_best_model("best_completion")

            # 训练结束
            self.finalize_training()

        except KeyboardInterrupt:
            print(f"\n⚠️ 训练被用户中断")
            self.finalize_training()

        except Exception as e:
            print(f"\n❌ 训练过程中发生错误: {e}")
            self.finalize_training()
            raise

        return self.get_training_summary()

    def run_episode(self, episode: int) -> Dict[str, Any]:
        """
        运行一个episode

        Args:
            episode: episode编号

        Returns:
            episode_data: episode数据字典
        """
        # 重置环境和算法
        observations = self.env.reset()
        self.algorithm.reset_episode()

        episode_rewards = [0.0] * self.config.N_UAVS
        episode_steps = 0

        # 初始化 previous_comm（每个sender的默认通信）
        n = self.config.N_UAVS
        default_comm = lambda j: {
            'sender_id': j,
            'step_idx': -1,
            'position': [0.0, 0.0],
            'last_action_task': -1,
            'confidence': 1.0  # 真实通信数据应该有高置信度
        }
        raw_previous_comms = {j: default_comm(j) for j in range(n)}

        while not self.env.is_terminal():
            if self.enable_communication:
                # 1. 执行通信阶段，获取通信状态（格式：{sender_id: {receiver_id: bool}})
                communication_status = self.env.pre_step()

                # 处理通信数据
                if self.enable_bayesian:
                    # 启用贝叶斯信念系统时的处理
                    processed_communication_datas = self.algorithm._process_communication_with_bayesian(raw_previous_comms, communication_status, observations)
                else:
                    # 非贝叶斯模式：转换通信数据格式为每个接收者的视角，
                    # 并根据 communication_status 把失败的链路替换为 default_comm
                    processed_communication_datas = {}
                    for receiver_id in range(self.config.N_UAVS):
                        processed_communication_datas[receiver_id] = {}
                        for sender_id, comm_data in raw_previous_comms.items():
                            if sender_id == receiver_id:  # 不接收自己的通信
                                continue
                            comm_success = communication_status[sender_id][receiver_id]
                            if comm_success:
                                # 通信成功时，使用真实数据并设置高置信度
                                real_comm_data = comm_data.copy()
                                real_comm_data['confidence'] = 1.0  # 真实通信数据置信度为1.0
                                processed_communication_datas[receiver_id][sender_id] = real_comm_data
                            else:
                                # 通信失败时，使用中等置信度的默认数据
                                # 这样网络必须学会处理不确定信息，而不是完全忽略
                                failed_comm_data = default_comm(sender_id)
                                # 添加一些随机噪声到默认位置，模拟不确定性
                                failed_comm_data['position'] = [
                                    np.random.uniform(0, self.config.MAP_SIZE[0] * 0.1),  # 随机位置噪声
                                    np.random.uniform(0, self.config.MAP_SIZE[1] * 0.1)
                                ]
                                failed_comm_data['confidence'] = 0.5  # 这样是不是效果就差了 # 中等置信度，让网络学会处理不确定信息
                                processed_communication_datas[receiver_id][sender_id] = failed_comm_data


                # 2. 基于观测选择动作（传递通信状态给贝叶斯系统）
                actions, current_comms = self.algorithm.select_actions(observations, processed_communication_datas) 
                
                # 3. 构建动作字典
                actions_dict = {uav_id: actions[uav_id] for uav_id in range(self.config.N_UAVS)}

                # 4. 为下一步准备通信信息（把 current_comm 赋给 previous_comm）
                raw_previous_comms = current_comms
            
            else:
                # 1. 基于观测选择动作（可能包含或不包含通信结果）
                actions = self.algorithm.select_actions(observations) 
                
                # 2. 构建动作字典
                actions_dict = {uav_id: actions[uav_id] for uav_id in range(self.config.N_UAVS)}

            # 行动作并获取结果
            next_observations, rewards, done = self.env.step(actions_dict)
            
            # 准备经验
            experiences = []
            # 遍历奖励字典中的无人机ID（这些是需要存储经验的无人机）    
            for reward_info in rewards:
                uav_id = reward_info['uav_id']
                if self.enable_communication:
                    # 为每个UAV提取其接收到的通信数据
                    uav_comm_data = processed_communication_datas.get(uav_id, {})
                    state_vec = self.algorithm.agents[uav_id].get_state(observations[uav_id], uav_comm_data)
                    next_state_vec = self.algorithm.agents[uav_id].get_state(next_observations[uav_id], uav_comm_data)
                    experience = (
                        state_vec,
                        reward_info['task_id'], 
                        reward_info['reward'],
                        next_state_vec,
                        done
                    )
                    experiences.append((uav_id, experience))  # 添加UAV ID
                    episode_rewards[uav_id] += reward_info['reward']
                else:
                    state_vec = self.algorithm.agents[uav_id].get_state(observations[uav_id])
                    next_state_vec = self.algorithm.agents[uav_id].get_state(next_observations[uav_id])
                    experience = (
                        state_vec,
                        reward_info['task_id'], 
                        reward_info['reward'],
                        next_state_vec,
                        done
                    )
                    experiences.append((uav_id, experience))  # 添加UAV ID
                    episode_rewards[uav_id] += reward_info['reward']

            # 更新算法
            training_metrics = self.algorithm.update(experiences)

            observations = next_observations
            episode_steps += 1
            self.total_steps += 1

        # 获取episode总结
        episode_summary = self.env.get_episode_summary()

        # 添加训练信息
        episode_summary.update({
            'episode': episode,
            'episode_rewards': episode_rewards,
            'average_reward': np.mean(episode_rewards),
            'episode_steps': episode_steps,
            'training_metrics': training_metrics,
            'algorithm_info': self.algorithm.get_training_info()
        })

        return episode_summary

    def visualize_episode(self, episode: int, episode_data: Dict):
        """
        可视化单个episode的无人机轨迹和任务完成情况
        
        Args:
            episode: episode编号
            episode_data: episode数据
        """
        if episode % 100 != 0:
            return
            
        # 设置图形样式和中文字体
        try:
            plt.style.use('seaborn-v0_8')
        except:
            try:
                plt.style.use('seaborn')
            except:
                pass  # 使用默认样式
        
        # 设置中文字体
        import matplotlib.font_manager as fm
        
        # 尝试设置中文字体
        chinese_fonts = ['PingFang SC', 'Hiragino Sans GB', 'STHeiti', 'SimHei', 'Microsoft YaHei']
        font_found = False
        
        for font_name in chinese_fonts:
            try:
                # 检查字体是否可用
                font_list = [f.name for f in fm.fontManager.ttflist]
                if font_name in font_list:
                    plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                    plt.rcParams['axes.unicode_minus'] = False
                    font_found = True
                    break
            except:
                continue
        
        if not font_found:
            # 如果没有找到中文字体，使用英文标题
            print("Warning: 未找到中文字体，将使用英文标题")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Episode {episode} - 无人机协调任务执行可视化', fontsize=16, fontweight='bold')
        
        # 获取轨迹和任务数据
        trajectories = episode_data.get('uav_trajectories', [])
        
        # 1. 无人机轨迹图
        ax1.set_title('无人机飞行轨迹', fontsize=14, fontweight='bold')
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        
        # 绘制任务位置
        task_positions = [(task.position[0], task.position[1]) for task in self.env.tasks]
        completed_tasks_set = self.env.completed_tasks  # 获取已完成任务的集合
        
        completed_label_added = False
        uncompleted_label_added = False
        
        for i, (task, pos) in enumerate(zip(self.env.tasks, task_positions)):
            if task.status == "completed" or i in completed_tasks_set:
                ax1.scatter(pos[0], pos[1], c='lightgreen', s=200, marker='s', 
                           edgecolors='darkgreen', linewidth=2, alpha=0.8, 
                           label='已完成任务' if not completed_label_added else "")
                completed_label_added = True
            else:
                ax1.scatter(pos[0], pos[1], c='lightcoral', s=200, marker='s', 
                           edgecolors='darkred', linewidth=2, alpha=0.8, 
                           label='未完成任务' if not uncompleted_label_added else "")
                uncompleted_label_added = True
            ax1.text(pos[0], pos[1], f'T{i}', ha='center', va='center', fontweight='bold', fontsize=8)
        
        # 绘制无人机轨迹
        for uav_id, trajectory in enumerate(trajectories):
            if len(trajectory) > 1:
                x_coords = [pos[0] for pos in trajectory]
                y_coords = [pos[1] for pos in trajectory]
                
                # 绘制轨迹线
                ax1.plot(x_coords, y_coords, color=colors[uav_id % len(colors)], 
                        linewidth=2, alpha=0.7, label=f'UAV-{uav_id}')
                
                # 标记起始点
                ax1.scatter(x_coords[0], y_coords[0], color=colors[uav_id % len(colors)], 
                           s=100, marker='o', edgecolors='black', linewidth=2)
                ax1.text(x_coords[0], y_coords[0], f'S{uav_id}', ha='center', va='center', 
                        fontweight='bold', fontsize=8, color='white')
                
                # 标记结束点
                ax1.scatter(x_coords[-1], y_coords[-1], color=colors[uav_id % len(colors)], 
                           s=100, marker='*', edgecolors='black', linewidth=2)
        
        ax1.set_xlabel('X坐标 (km)', fontsize=12)
        ax1.set_ylabel('Y坐标 (km)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.set_aspect('equal')
        
        # 2. 任务完成统计
        ax2.set_title('任务完成情况统计', fontsize=14, fontweight='bold')
        
        completion_rate = episode_data.get('completion_rate', 0)
        conflicted_tasks = episode_data.get('conflicted_tasks', 0)
        total_tasks = len(self.env.tasks)
        
        categories = ['已完成', '冲突任务', '未完成']
        values = [completed_tasks, conflicted_tasks, total_tasks - completed_tasks - conflicted_tasks]
        colors_pie = ['lightgreen', 'orange', 'lightcoral']
        
        wedges, texts, autotexts = ax2.pie(values, labels=categories, colors=colors_pie, 
                                          autopct='%1.1f%%', startangle=90)
        
        # 添加数值标签
        for i, (wedge, autotext) in enumerate(zip(wedges, autotexts)):
            autotext.set_color('black')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(10)
        
        # 3. 能耗和效率分析
        ax3.set_title('能耗与效率分析', fontsize=14, fontweight='bold')
        
        total_energy = episode_data.get('total_energy_consumed', 0)
        efficiency = episode_data.get('efficiency', 0)
        remaining_batteries = episode_data.get('remaining_battery', [])
        
        # 创建双y轴
        ax3_twin = ax3.twinx()
        
        # 绘制剩余电量
        uav_ids = list(range(len(remaining_batteries)))
        bars1 = ax3.bar([x - 0.2 for x in uav_ids], remaining_batteries, 
                       width=0.4, color='skyblue', alpha=0.7, label='剩余电量')
        
        # 绘制效率（右y轴）
        ax3_twin.axhline(y=efficiency, color='red', linestyle='--', linewidth=2, label=f'效率: {efficiency:.2f}')
        
        ax3.set_xlabel('无人机ID', fontsize=12)
        ax3.set_ylabel('剩余电量 (kJ)', fontsize=12, color='blue')
        ax3_twin.set_ylabel('效率', fontsize=12, color='red')
        ax3.set_xticks(uav_ids)
        ax3.set_xticklabels([f'UAV-{i}' for i in uav_ids])
        
        # 添加数值标签
        for bar, battery in zip(bars1, remaining_batteries):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{battery:.1f}', ha='center', va='bottom', fontweight='bold')
        
        ax3.legend(loc='upper left')
        ax3_twin.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)
        
        # 4. 训练进度指标
        ax4.set_title('训练进度指标', fontsize=14, fontweight='bold')
        
        # 获取最近的训练数据
        recent_episodes = self.episode_logs[-min(100, len(self.episode_logs)):]
        if recent_episodes:
            episodes_x = [ep['episode'] for ep in recent_episodes]
            completion_rates = [ep.get('completion_rate', 0) for ep in recent_episodes]
            efficiencies = [ep.get('efficiency', 0) for ep in recent_episodes]
            
            ax4_twin = ax4.twinx()
            
            # 绘制完成率趋势
            line1 = ax4.plot(episodes_x, completion_rates, color='green', linewidth=2, 
                           marker='o', markersize=3, label='任务完成率')
            
            # 绘制效率趋势
            line2 = ax4_twin.plot(episodes_x, efficiencies, color='purple', linewidth=2, 
                                marker='s', markersize=3, label='效率')
            
            ax4.set_xlabel('Episode', fontsize=12)
            ax4.set_ylabel('任务完成率', fontsize=12, color='green')
            ax4_twin.set_ylabel('效率', fontsize=12, color='purple')
            
            # 添加趋势线
            if len(episodes_x) > 1:
                z1 = np.polyfit(episodes_x, completion_rates, 1)
                p1 = np.poly1d(z1)
                ax4.plot(episodes_x, p1(episodes_x), "--", color='lightgreen', alpha=0.8)
                
                z2 = np.polyfit(episodes_x, efficiencies, 1)
                p2 = np.poly1d(z2)
                ax4_twin.plot(episodes_x, p2(episodes_x), "--", color='plum', alpha=0.8)
            
            ax4.legend(loc='upper left')
            ax4_twin.legend(loc='upper right')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图片
        viz_dir = os.path.join(self.save_dir, 'visualizations')
        os.makedirs(viz_dir, exist_ok=True)
        
        filename = f'episode_{episode:05d}_visualization.png'
        filepath = os.path.join(viz_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        
        print(f"📊 Episode {episode} 可视化图表已保存: {filepath}")
        
        # 显示图表（可选）
        if hasattr(self.config, 'SHOW_PLOTS') and self.config.SHOW_PLOTS:
            plt.show()
        else:
            plt.close()

    def log_to_tensorboard(self, episode: int, episode_data: Dict):
        """记录到TensorBoard"""
        if not self.writer:
            return

        # 性能指标
        self.writer.add_scalar('Performance/Efficiency', episode_data['efficiency'], episode)
        self.writer.add_scalar('Performance/CompletionRate', episode_data['completion_rate'], episode)
        self.writer.add_scalar('Performance/TotalTasksCompleted', episode_data['total_tasks_completed'], episode)
        self.writer.add_scalar('Performance/TotalEnergyConsumed', episode_data['total_energy_consumed'], episode)
        self.writer.add_scalar('Performance/EpisodeLength', episode_data['episode_length'], episode)
        
        # 任务冲突统计
        self.writer.add_scalar('Conflicts/ConflictTasks', episode_data['conflicted_tasks'], episode)
        
        # 只有当通信成功率为数值时才记录到TensorBoard
        comm_success_rate = episode_data.get('communication_success_rate')
        if comm_success_rate is not None and isinstance(comm_success_rate, (int, float)):
            self.writer.add_scalar('Performance/CommunicationSuccessRate', comm_success_rate, episode)

        # 奖励
        for i, reward in enumerate(episode_data['episode_rewards']):
            self.writer.add_scalar(f'Rewards/UAV_{i}', reward, episode)
        self.writer.add_scalar('Rewards/Average', episode_data['average_reward'], episode)

        # 训练指标
        training_metrics = episode_data.get('training_metrics', {})
        for key, value in training_metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'Training/{key}', value, episode)

        # 电量剩余 (使用平均电量)
        if 'avg_battery_remaining' in episode_data:
            self.writer.add_scalar('Battery/Average_Remaining', episode_data['avg_battery_remaining'], episode)

        # 算法特定信息
        algorithm_info = episode_data.get('algorithm_info', {})
        if 'belief_summaries' in algorithm_info:
            # BE-DQN特定的信念系统信息
            for i, belief_summary in enumerate(algorithm_info['belief_summaries']):
                for neighbor_id, neighbor_info in belief_summary.get('neighbors', {}).items():
                    if isinstance(neighbor_info, dict):
                        confidence = neighbor_info.get('confidence', 0)
                        self.writer.add_scalar(f'Beliefs/UAV_{i}_Neighbor_{neighbor_id}_Confidence', confidence,
                                               episode)

    def print_progress(self, episode: int, episode_data: Dict):
        """打印训练进度"""
        print(f"\n📊 Episode {episode}")
        print(f"   任务完成: {episode_data['total_tasks_completed']}/{self.config.N_TASKS} "
              f"({episode_data['completion_rate']:.2%})")
        print(f"   效率指标: {episode_data['efficiency']:.2f}")
        print(f"   总能耗: {episode_data['total_energy_consumed']:.2f}")
        
        # 数据量统计
        total_data = episode_data.get('total_data', 0.0)
        print(f"   收集数据量: {total_data}")
        
        # 冲突统计信息
        print(f"   冲突任务数目: {episode_data['conflicted_tasks']}")
        print(f"   Episode长度: {episode_data['episode_length']}")
        print(f"   平均奖励: {episode_data['average_reward']:.2f}")

        # 训练指标
        training_metrics = episode_data.get('training_metrics', {})
        if 'average_loss' in training_metrics:
            print(f"   平均Loss: {training_metrics['average_loss']:.6f}")
        if 'average_epsilon' in training_metrics:
            print(f"   平均Epsilon: {training_metrics['average_epsilon']:.3f}")

        # 通信成功率
        comm_rate = episode_data.get('communication_success_rate', 0)
        if comm_rate is None:
            print(f"   通信成功率: N/A (无通信算法)")
        elif isinstance(comm_rate, str):
            print(f"   通信成功率: {comm_rate}")
        else:
            print(f"   通信成功率: {comm_rate:.2%}")

    def save_checkpoint(self, episode: int):
        """保存检查点"""
        checkpoint_dir = os.path.join(self.save_dir, "models", f"episode_{episode}")
        self.algorithm.save_models(checkpoint_dir)

        # 保存episode日志
        # self.save_episode_logs()

        print(f"💾 已保存第 {episode} 轮检查点")

    def save_best_model(self, model_type: str):
        """保存最佳模型"""
        best_dir = os.path.join(self.save_dir, "models", model_type)
        self.algorithm.save_models(best_dir)

    def save_config(self):
        """保存配置"""
        config_dict = {}

        # 保存配置类的属性
        for attr in dir(self.config):
            if not attr.startswith('_') and not callable(getattr(self.config, attr)):
                value = getattr(self.config, attr)
                if not isinstance(value, type):  # 排除内部类
                    config_dict[attr] = value

        # 添加算法信息
        config_dict['algorithm_name'] = self.algorithm.name
        config_dict['experiment_name'] = self.experiment_name
        config_dict['timestamp'] = self.timestamp

        config_path = os.path.join(self.save_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)

    # def save_episode_logs(self):
    #     """保存episode日志"""
    #     logs_path = os.path.join(self.save_dir, "training_log.json")
    #     log_data = {'episodes': self.episode_logs}  # 包装成正确格式
    #     with open(logs_path, 'w') as f:
    #         json.dump(log_data, f, indent=2, default=str)

    def should_early_stop(self, episode: int) -> bool:
        """
        检查是否应该早停

        Args:
            episode: 当前episode

        Returns:
            should_stop: 是否应该早停
        """
        # 简单的早停策略：如果最近100个episode的平均完成率达到95%
        if episode < 100:
            return False

        recent_episodes = self.episode_logs[-100:]
        avg_completion_rate = np.mean([ep['completion_rate'] for ep in recent_episodes])

        return avg_completion_rate >= 0.95

    def finalize_training(self):
        """完成训练"""
        training_time = time.time() - self.training_start_time

        # 保存最终模型
        final_dir = os.path.join(self.save_dir, "models", "final")
        self.algorithm.save_models(final_dir)

        # 保存日志
        # self.save_episode_logs()

        # 生成图表
        self.generate_plots()

        # 保存训练总结
        self.save_training_summary(training_time)

        # 关闭TensorBoard
        if self.writer:
            self.writer.close()

        print(f"\n🎉 训练完成！")
        print(f"📁 结果保存在: {self.save_dir}")
        print(f"⏰ 训练时间: {training_time / 3600:.2f} 小时")
        print(f"🏆 最佳效率: {self.best_efficiency:.4f}")

    def generate_plots(self):
        """生成训练曲线图"""
        if len(self.episode_logs) < 10:
            return

        episodes = range(len(self.episode_logs))

        # 提取数据
        efficiencies = [log['efficiency'] for log in self.episode_logs]
        completion_rates = [log['completion_rate'] for log in self.episode_logs]
        avg_rewards = [log['average_reward'] for log in self.episode_logs]
        energy_consumptions = [log['total_energy_consumed'] for log in self.episode_logs]

        # 创建图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        # 效率曲线
        ax1.plot(episodes, efficiencies, 'b-', alpha=0.7)
        ax1.plot(episodes, self._moving_average(efficiencies, 50), 'r-', linewidth=2, label='50-episode MA')
        ax1.set_title('Training Efficiency')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Efficiency (Data/Energy)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 任务完成率曲线
        ax2.plot(episodes, completion_rates, 'g-', alpha=0.7)
        ax2.plot(episodes, self._moving_average(completion_rates, 50), 'r-', linewidth=2, label='50-episode MA')
        ax2.set_title('Task Completion Rate')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Completion Rate')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 平均奖励曲线
        ax3.plot(episodes, avg_rewards, 'm-', alpha=0.7)
        ax3.plot(episodes, self._moving_average(avg_rewards, 50), 'r-', linewidth=2, label='50-episode MA')
        ax3.set_title('Average Episode Reward')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Average Reward')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 能耗曲线
        ax4.plot(episodes, energy_consumptions, 'orange', alpha=0.7)
        ax4.plot(episodes, self._moving_average(energy_consumptions, 50), 'r-', linewidth=2, label='50-episode MA')
        ax4.set_title('Total Energy Consumption')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Energy Consumed')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'training_curves.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # 生成性能分布图
        self._plot_performance_distribution()

    def _moving_average(self, data: List[float], window: int) -> List[float]:
        """计算移动平均"""
        if len(data) < window:
            return data

        ma = []
        for i in range(len(data)):
            start = max(0, i - window + 1)
            ma.append(np.mean(data[start:i + 1]))
        return ma

    def _plot_performance_distribution(self):
        """绘制性能分布图"""
        if len(self.episode_logs) < 100:
            return

        # 取最后1/3的episodes分析收敛性能
        recent_episodes = self.episode_logs[-len(self.episode_logs) // 3:]

        efficiencies = [ep['efficiency'] for ep in recent_episodes]
        completion_rates = [ep['completion_rate'] for ep in recent_episodes]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 效率分布
        ax1.hist(efficiencies, bins=20, alpha=0.7, color='blue', edgecolor='black')
        ax1.axvline(np.mean(efficiencies), color='red', linestyle='--',
                    label=f'Mean: {np.mean(efficiencies):.4f}')
        ax1.set_title('Efficiency Distribution (Last 1/3 Episodes)')
        ax1.set_xlabel('Efficiency')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 完成率分布
        ax2.hist(completion_rates, bins=20, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(np.mean(completion_rates), color='red', linestyle='--',
                    label=f'Mean: {np.mean(completion_rates):.2%}')
        ax2.set_title('Completion Rate Distribution (Last 1/3 Episodes)')
        ax2.set_xlabel('Completion Rate')
        ax2.set_ylabel('Frequency')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'plots', 'performance_distribution.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    def save_training_summary(self, training_time: float):
        """保存训练总结"""
        if not self.episode_logs:
            return

        # 计算统计数据
        efficiencies = [log['efficiency'] for log in self.episode_logs]
        completion_rates = [log['completion_rate'] for log in self.episode_logs]
        avg_rewards = [log['average_reward'] for log in self.episode_logs]
        # task_conflicts = [log.get('task_conflicts', 0) for log in self.episode_logs]

        # 最后1/3 episodes的性能
        recent_count = len(self.episode_logs) // 3
        if recent_count > 0:
            recent_efficiency = np.mean(efficiencies[-recent_count:])
            recent_completion = np.mean(completion_rates[-recent_count:])
            recent_reward = np.mean(avg_rewards[-recent_count:])
        else:
            recent_efficiency = efficiencies[-1] if efficiencies else 0
            recent_completion = completion_rates[-1] if completion_rates else 0
            recent_reward = avg_rewards[-1] if avg_rewards else 0

        summary = {
            'experiment_info': {
                'algorithm': self.algorithm.name,
                'experiment_name': self.experiment_name,
                'training_time_hours': training_time / 3600,
                'total_episodes': self.total_episodes,
                'total_steps': self.total_steps,
                'config': {
                    'n_uavs': self.config.N_UAVS,
                    'n_tasks': self.config.N_TASKS,
                    'max_episodes': self.config.MAX_EPISODES,
                    'state_dim': self.config.STATE_DIM_WITH_COMM,
                    'action_dim': self.config.ACTION_DIM
                }
            },
            'performance_metrics': {
                'best_efficiency': self.best_efficiency,
                'best_completion_rate': self.best_completion_rate,
                'final_efficiency': efficiencies[-1] if efficiencies else 0,
                'final_completion_rate': completion_rates[-1] if completion_rates else 0,
                'average_efficiency': np.mean(efficiencies),
                'average_completion_rate': np.mean(completion_rates),
                'recent_efficiency': recent_efficiency,
                'recent_completion_rate': recent_completion,
                'recent_average_reward': recent_reward
                # 'total_task_conflicts': sum(task_conflicts),
                # 'average_task_conflicts_per_episode': np.mean(task_conflicts),
                # 'final_task_conflicts': task_conflicts[-1] if task_conflicts else 0
            },
            'training_stability': {
                'efficiency_std': np.std(efficiencies),
                'completion_rate_std': np.std(completion_rates),
                'efficiency_trend': 'improving' if efficiencies[-1] > efficiencies[0] else 'declining',
                'convergence_episode': self._find_convergence_episode()
            }
        }

        summary_path = os.path.join(self.save_dir, "training_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        return summary

    def _find_convergence_episode(self) -> int:
        """找到收敛的episode"""
        if len(self.episode_logs) < 100:
            return -1

        efficiencies = [log['efficiency'] for log in self.episode_logs]

        # 寻找效率稳定的点（连续50个episode的标准差小于阈值）
        window = 50
        threshold = 0.001

        for i in range(window, len(efficiencies)):
            window_data = efficiencies[i - window:i]
            if np.std(window_data) < threshold:
                return i - window

        return -1  # 未收敛

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练总结"""
        if not self.episode_logs:
            return {'status': 'no_data'}

        training_time = time.time() - self.training_start_time
        return self.save_training_summary(training_time)


class EvaluationMetrics:
    """评估指标计算器"""

    @staticmethod
    def calculate_efficiency(episode_logs: List[Dict]) -> Dict[str, float]:
        """计算效率指标"""
        efficiencies = [log['efficiency'] for log in episode_logs]

        return {
            'mean': np.mean(efficiencies),
            'std': np.std(efficiencies),
            'min': np.min(efficiencies),
            'max': np.max(efficiencies),
            'median': np.median(efficiencies)
        }

    @staticmethod
    def calculate_completion_metrics(episode_logs: List[Dict]) -> Dict[str, float]:
        """计算任务完成指标"""
        completion_rates = [log['completion_rate'] for log in episode_logs]
        total_tasks = [log['total_tasks_completed'] for log in episode_logs]

        return {
            'mean_completion_rate': np.mean(completion_rates),
            'std_completion_rate': np.std(completion_rates),
            'mean_tasks_completed': np.mean(total_tasks),
            'success_rate': np.mean([1 if rate > 0.9 else 0 for rate in completion_rates])
        }

    @staticmethod
    def calculate_convergence_metrics(episode_logs: List[Dict]) -> Dict[str, Any]:
        """计算收敛性指标"""
        if len(episode_logs) < 100:
            return {'status': 'insufficient_data'}

        efficiencies = [log['efficiency'] for log in episode_logs]

        # 计算最后25%的episodes的稳定性
        last_quarter = efficiencies[-len(efficiencies) // 4:]

        return {
            'final_performance_std': np.std(last_quarter),
            'final_performance_mean': np.mean(last_quarter),
            'improvement_ratio': last_quarter[-1] / efficiencies[0] if efficiencies[0] > 0 else float('inf'),
            'convergence_stability': 'stable' if np.std(last_quarter) < 0.01 else 'unstable'
        }