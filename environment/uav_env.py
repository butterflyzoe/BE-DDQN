#!/usr/bin/env python3
"""
@Time    : 2025/7/3 13:48
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : uav_env.py
"""

import random
import numpy as np
from typing import List, Dict, Tuple, Optional
from .task import Task
from .physics import EnergyModel, UAVPhysics, calculate_distance
import math


class UAVEnvironment:
    """UAV多智能体环境类"""

    def __init__(self, config=None, algorithm_name=None):
        """
        初始化环境

        Args:
            config: 配置对象
            algorithm_name: 算法名称，用于判断是否为无通信算法
        """
        if config is None:
            from config.config import Config
            config = Config

        self.config = config
        self.algorithm_name = algorithm_name
        self.name = f"UAVEnvironment_{algorithm_name}" if algorithm_name else "UAVEnvironment"
        
        # 根据算法名称设置正确的状态维度
        if algorithm_name:
            self.config.set_algorithm_state_dim(algorithm_name)
        
        self.n_uavs = config.N_UAVS
        self.n_tasks = config.N_TASKS
        self.current_step = 0
        self.max_steps = config.MAX_STEPS_PER_EPISODE

        # 初始化UAV
        self.uavs = []
        # 动态生成足够的初始位置
        # base_positions = [(600, 600), (650, 600), (600, 650), (650, 650), (700, 600), (600, 700), (700, 650), (650, 700)]
        # self.initial_positions = base_positions[:self.n_uavs] if self.n_uavs <= len(base_positions) else base_positions + [(600 + i*50, 600 + i*50) for i in range(len(base_positions), self.n_uavs)]
        # 把 UAV 初始位置设为靠近4个聚类中心（或在簇周围稍微扰动）
        cluster_centers = [
            (250, 250), (250, 750), (750, 250), (750, 750)
        ]
        initial_positions = []
        for i in range(self.n_uavs):
            center = cluster_centers[i % len(cluster_centers)]
            # 在中心附近随机扰动 20~60m
            dx = np.random.uniform(-60, 60)
            dy = np.random.uniform(-60, 60)
            x = np.clip(center[0] + dx, 10, self.config.MAP_SIZE[0] - 10)
            y = np.clip(center[1] + dy, 10, self.config.MAP_SIZE[1] - 10)
            initial_positions.append((x, y))

        self.initial_positions = initial_positions

        for i in range(self.n_uavs):
            uav = UAV(i, self.initial_positions[i], config)
            self.uavs.append(uav)

        # 初始化任务
        self.tasks = []
        self.generate_tasks()
        print("任务生成总量:", sum([task.data_size for task in self.tasks]))


        # 通信相关
        self.communication_failure_rate = self.config.COMMUNICATION_FAILURE_RATE

        # 计算有哪些是冲突过的任务
        self.task_selection_record = {task_id: set() for task_id in range(self.n_tasks)}

        # 统计信息
        self.episode_stats = {
            'total_tasks_completed': 0,
            'total_energy_consumed': 0.0,
            'uav_trajectories': [[] for _ in range(self.n_uavs)],
            'communication_failures': 0,
            'communication_attempts': 0,
            # 'total_conflicts': 0,  # 重置任务冲突次数
            'conflicted_tasks': 0  # 冲突的任务数
        }
        
        # 通信结果记录
        self.last_comm_results = {}  # 记录上一步的通信结果

    def generate_tasks(self):
        """生成任务（总量固定为 target_total）"""
        self.tasks = []
        target_total = 12000  # 总数据量
        
        task_positions = self.generate_clustered_positions()
        raw_sizes = [random.randint(200, 400) for _ in range(self.n_tasks)]
        total_raw = sum(raw_sizes)
        
        scaled_sizes = []
        for size in raw_sizes:
            scaled_sizes.append(int(size / total_raw * target_total))
        
        # 最后一个任务补偿误差
        diff = target_total - sum(scaled_sizes)
        scaled_sizes[-1] += diff
        
        for i in range(self.n_tasks):
            task = Task(
                task_id=i,
                position=task_positions[i],
                data_size=scaled_sizes[i],
                priority=random.randint(1, 5)
            )
            self.tasks.append(task)

    def generate_clustered_positions(self) -> List[Tuple[float, float]]:
        """生成聚类位置分布"""
        positions = []
        n_clusters = 4
        tasks_per_cluster = int(self.n_tasks * 0.7)

        # 4个聚类中心
        cluster_centers = [
            (250, 250), (250, 750), (750, 250), (750, 750)
        ]

        # 生成聚类任务
        for i in range(tasks_per_cluster):
            center = cluster_centers[i % n_clusters]
            # 在聚类中心周围随机分布
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.random.uniform(100, 200)  # 半径100-200，避免过于密集

            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)

            # 确保在地图范围内
            x = np.clip(x, 10, self.config.MAP_SIZE[0] - 10)
            y = np.clip(y, 10, self.config.MAP_SIZE[1] - 10)

            positions.append((x, y))

        # 生成随机任务（30%）
        remaining_tasks = self.n_tasks - tasks_per_cluster
        for i in range(remaining_tasks):
            x = np.random.uniform(20, self.config.MAP_SIZE[0] - 20)
            y = np.random.uniform(20, self.config.MAP_SIZE[1] - 20)
            positions.append((x, y))

        return positions

    def reset(self) -> List[Dict]:
        """
        重置环境

        Returns:
            observations: 初始观测列表
        """
        self.current_step = 0
        self.completed_tasks = set()

        # 重置UAV
        for i, uav in enumerate(self.uavs):
            uav.reset(self.initial_positions[i])

        # 重置任务
        for task in self.tasks:
            task.reset()

        # 重置任务选择记录
        self.task_selection_record = {task_id: set() for task_id in range(self.n_tasks)}

        # 重置统计
        self.episode_stats = {
            'total_tasks_completed': 0,
            'total_energy_consumed': 0.0,
            'total_weighted_data': 0.0,
            'task_completion_times': [],
            'uav_trajectories': [[] for _ in range(self.n_uavs)],
            'communication_failures': 0,
            'communication_attempts': 0
        }
        
        # 重置奖励相关的历史记录
        self.uav_task_history = {i: [] for i in range(len(self.uavs))}
        self.uav_region_assignment = {i: None for i in range(len(self.uavs))}

        return self.get_observations()

    def step(self, actions_dict: Dict[int, int]) -> Tuple[List[Dict], List[float], bool]:
        """
        执行一步

        Args:
            actions: 所有UAV的动作列表

        Returns:
            observations: 新观测列表
            rewards: 奖励列表
            done: 是否终止
        """
        self.current_step += 1
        can_calculate_reward_lists = []

        # 记录轨迹
        for i, uav in enumerate(self.uavs):
            self.episode_stats['uav_trajectories'][i].append(tuple(uav.position))
        
        # 2. 执行动作、更新环境
        step_results = []
        for uav_id, action in actions_dict.items():
            uav = self.uavs[uav_id]
            
            # 这里就调用了UAV的step函数了
            result = self.uavs[uav_id].step(action, self.tasks, self.current_step)
            # if uav_id == 0:
            #     print('存入uav_result之前', uav.uav_result)
            uav.uav_result = {
                'uav_id': result['uav_id'],
                'action': uav.uav_result['action'] if result['action'] == self.config.N_TASKS else result['action'],
                'energy_consumed': uav.uav_result['energy_consumed'] + result['energy_consumed'],
                'task_completed': result['task_completed'],
                'collecting_data': result['collecting_data'],
                'invalid_choice': result['invalid_choice']
            }
            # if uav_id == 0:
            #     print('检查一下是否存入uav_result', uav.uav_result, '\n')
            step_results.append(result)
            
            # 统计能量消耗
            self.episode_stats['total_energy_consumed'] += result['energy_consumed']
            
            # 记录任务选择（用于最后计算整个episode里有多少任务是冲突的）
            if 0 <= action < self.n_tasks:
                self.task_selection_record[action].add(uav_id)
        
            # 如果是结束了任务、才计算奖励
            if uav.uav_result['task_completed'] or uav.uav_result['invalid_choice']:
                can_calculate_reward_lists.append(uav.uav_result)
        
        # print('这些是需要存储的经验！！！', can_calculate_reward_lists, '\n')

        rewards = self.calculate_rewards(can_calculate_reward_lists)
        
        # 处理所有UAV的任务完成和无效选择情况
        for uav in self.uavs:
            # 如果任务完成
            if uav.uav_result['task_completed']:
                # 注意：此时UAV的current_task_id已经在UAV.step()中被设置为-1
                # 我们需要从result中获取完成的任务ID
                # print('完成的任务是', uav.uav_result['action'])
                task = self.tasks[uav.uav_result['action']]
                
                self.completed_tasks.add(task.id)
                self.episode_stats['total_tasks_completed'] += 1
                self.episode_stats['total_weighted_data'] += task.get_weighted_value()
                self.episode_stats['task_completion_times'].append(self.current_step)
            # 如果是无效选择
            elif uav.uav_result['invalid_choice']:
                uav.current_task_id = -1
                uav.task_progress = 0
        
        # 获取新的观测
        observations = self.get_observations()
        
        # 判断是否结束
        done = self.is_terminal()
        
        return observations, rewards, done

    def pre_step(self) -> Dict[int, Dict[int, bool]]:
        """
        执行通信阶段，在动作选择之前调用
        
        Returns:
            communication_results: 通信结果字典
        """
        # 执行通信，决定通信是否成功
        communication_results = self.perform_communication()
        # 更新last_comm_results以便get_observations使用
        self.last_comm_results = communication_results
        # 返回通信结果供算法使用
        return communication_results

    def calculate_rewards(self, step_results: List[Dict]) -> List[Dict]:
        """
        重新设计的奖励函数，鼓励区域协同和连续性任务执行
        核心思想：让无人机学会在自己负责的区域内连续完成任务
        """
        rewards = []
        
        # 初始化无人机历史任务记录（如果不存在）
        if not hasattr(self, 'uav_task_history'):
            self.uav_task_history = {i: [] for i in range(len(self.uavs))}
        if not hasattr(self, 'uav_region_assignment'):
            self.uav_region_assignment = {i: None for i in range(len(self.uavs))}
        
        # 定义区域中心
        regions = {
            0: (250, 250),  # 左下
            1: (250, 750),  # 左上
            2: (750, 250),  # 右下
            3: (750, 750)   # 右上
        }
        
        uav_positions = [uav.position for uav in self.uavs]
        
        for result in step_results:
            uav_id = int(result['uav_id'])
            reward = 0.0
            reward_completion = 0.0
            reward_continuity = 0.0
            reward_region_consistency = 0.0
            reward_efficiency = 0.0
           
            if result.get('task_completed', False):
                task = self.tasks[result['action']]
                task_pos = task.position
                
                # 1. 基础任务完成奖励
                task_value = (task.data_size - 200) / 200.0 * (task.priority / 5.0)
                reward_completion = 6.0 * (1 + task_value)  # 降低基础奖励
                
                # 2. 确定任务所属区域
                task_region = self._get_task_region(task_pos, regions)
                
                # 3. 区域一致性奖励 - 基于无人机的本地区域
                # 确定无人机的本地区域（基于初始位置）
                uav_pos = self.uavs[uav_id].position
                uav_home_region = self._get_task_region(uav_pos, regions)
                
                if self.uav_region_assignment[uav_id] is None:
                    # 首次分配区域
                    self.uav_region_assignment[uav_id] = task_region
                    if task_region == uav_home_region:
                        reward_region_consistency = 15.0  # 在本地区域工作奖励
                    else:
                        reward_region_consistency = -20.0  # 首次就跨区域惩罚
                elif self.uav_region_assignment[uav_id] == task_region:
                    # 在同一区域继续工作
                    if task_region == uav_home_region:
                        reward_region_consistency = 18.0  # 在本地区域连续工作高奖励
                    else:
                        reward_region_consistency = 8.0  # 在非本地区域连续工作低奖励
                else:
                    # 跨区域工作惩罚
                    if task_region == uav_home_region:
                        reward_region_consistency = -10.0  # 回到本地区域的切换惩罚较小
                    else:
                        reward_region_consistency = -30.0  # 跨到其他非本地区域惩罚更大
                    # 更新区域分配（允许切换，但有惩罚）
                    self.uav_region_assignment[uav_id] = task_region
                
                # 4. 连续性奖励 - 鼓励完成相邻任务
                if len(self.uav_task_history[uav_id]) > 0:
                    last_task_id = self.uav_task_history[uav_id][-1]
                    if last_task_id < len(self.tasks):
                        last_task_pos = self.tasks[last_task_id].position
                        distance_to_last = calculate_distance(task_pos, last_task_pos)
                        # 距离越近，连续性奖励越高
                        max_continuity_distance = 300.0  # 认为300km内为连续任务
                        if distance_to_last <= max_continuity_distance:
                            reward_continuity = 12.0 * (1 - distance_to_last / max_continuity_distance)  # 增加连续性奖励
                        else:
                            reward_continuity = -8.0  # 增加跳跃惩罚
                
                # 5. 路径效率奖励 - 基于无人机当前位置到任务的距离
                uav_pos = self.uavs[uav_id].position
                distance_to_task = calculate_distance(uav_pos, task_pos)
                max_distance = 500.0  # 合理的最大距离
                normalized_distance = min(distance_to_task / max_distance, 1.0)
                reward_efficiency = 8.0 * (1 - normalized_distance)  # 增加路径效率奖励
                
                # 6. 区域负载均衡奖励
                region_balance_reward = self._calculate_region_balance_reward(uav_id, task_region, regions)
                
                # 更新任务历史
                self.uav_task_history[uav_id].append(result['action'])
                # 只保留最近5个任务的历史
                if len(self.uav_task_history[uav_id]) > 5:
                    self.uav_task_history[uav_id].pop(0)
                
                reward = reward_completion + reward_region_consistency + reward_continuity + reward_efficiency + region_balance_reward
            
            # 无效选择惩罚
            elif result.get('invalid_choice', False):
                reward -= 30.0  # 增加无效选择惩罚
            
            # 奖励裁剪
            reward = np.clip(reward, -30.0, 40.0)
            
            # print(f"UAV {uav_id}: completion={reward_completion:.2f}, region_consistency={reward_region_consistency:.2f}, continuity={reward_continuity:.2f}, efficiency={reward_efficiency:.2f}, total={reward:.2f}")
            
            rewards.append({
                'uav_id': uav_id,
                'task_id': result['action'],
                'reward': reward
            })
            
        return rewards

    def _get_task_region(self, task_pos, regions):
        """确定任务属于哪个区域"""
        min_distance = float('inf')
        closest_region = 0
        
        for region_id, region_center in regions.items():
            distance = calculate_distance(task_pos, region_center)
            if distance < min_distance:
                min_distance = distance
                closest_region = region_id
        
        return closest_region
    
    def _calculate_region_balance_reward(self, uav_id, task_region, regions):
        """计算区域负载均衡奖励，避免所有无人机聚集在同一区域"""
        # 统计各区域的无人机数量
        region_counts = {i: 0 for i in range(len(regions))}
        
        for uid, assigned_region in self.uav_region_assignment.items():
            if assigned_region is not None:
                region_counts[assigned_region] += 1
        
        # 当前区域的无人机数量（包括当前无人机）
        current_region_count = region_counts[task_region]
        total_uavs = len(self.uavs)
        
        # 理想情况下每个区域应该有的无人机数量
        ideal_count_per_region = total_uavs / len(regions)
        
        # 如果当前区域无人机过多，给予负奖励；如果过少，给予正奖励
        if current_region_count <= ideal_count_per_region:
            return 5.0  # 增加鼓励进入负载较轻的区域
        elif current_region_count == ideal_count_per_region + 1:
            return 0.0  # 中性
        else:
            return -5.0  # 增加惩罚进入过载区域

    def perform_communication(self) -> Dict[int, Dict[int, Dict]]:
        """执行通信，只决定通信是否成功"""
        communication_status = {}
        
        for i in range(len(self.uavs)):
            communication_status[i] = {}
            
            for j in range(len(self.uavs)):
                if i != j:
                    self.episode_stats['communication_attempts'] += 1
                    
                    if random.random() > self.communication_failure_rate:
                        # 通信成功
                        communication_status[i][j] = True
                    else:
                        # 通信失败
                        communication_status[i][j] = False
                        self.episode_stats['communication_failures'] += 1
        
        return communication_status

    def get_observations(self) -> List[Dict]:
        """获取观测"""
        observations = []
        
        for i, uav in enumerate(self.uavs):
            # 自身状态
            self_state = uav.get_state_info()
            # 任务信息
            task_info = []
            for task in self.tasks:
                task_info.append({
                    'id': task.id,
                    'position': task.position,
                    'data_size': task.data_size,
                    'priority': task.priority,
                    'completed_uav': task.completed_uav,
                    'progress': task.progress,
                    'status': task.status
                })
            
            # 展平观测结构以匹配算法期望的格式
            observation = {
                'id': self_state['id'],
                'position': self_state['position'],
                'battery': self_state['battery'],
                'current_task_id': self_state['current_task_id'], # 这个也放着，如果有就说明不需要执行算法
                'task_progress': self_state['task_progress'], # 这个是方便自己调试看进度
                'total_energy_consumed': self_state['total_energy_consumed'],

                'task_info': task_info,

                'current_step': self.current_step,
                'max_steps': self.max_steps,
                'communication_results': self.last_comm_results.get(i, {}),
                'all_completed_tasks': self.completed_tasks
            }
            
            observations.append(observation)
        
        return observations

    def is_terminal(self) -> bool:
        """判断是否终止"""
        # 时间步数达到上限
        if self.current_step >= self.max_steps:
            return True
        
        # 所有任务完成
        if all(task.status == "completed" for task in self.tasks):
            return True
        
        # 所有UAV电量耗尽
        if all(uav.battery <= 0 for uav in self.uavs):
            return True
        
        return False

    def get_episode_summary(self) -> Dict:
        """
        获取episode总结

        Returns:
            summary: episode总结字典
        """
        # 计算效率：优化量纲，使效率指标更合理
        # 效率 = (所有： 完成的任务的数据量 × 该任务优先级) / (总能耗/1000)
        if self.completed_tasks:
            completed_count = sum(
                self.tasks[task_id].data_size * self.tasks[task_id].priority * math.exp(-0.002 * self.tasks[task_id].completion_time)
                for task_id in self.completed_tasks
            )
            energy_consumed_k = max(self.episode_stats['total_energy_consumed']/ 10, 0.1) 
            efficiency = completed_count / energy_consumed_k
        else:
            efficiency = 0.0
        
        # 完成的数据量
        if not hasattr(self, 'completed_tasks'):
            self.completed_tasks = set()
        total_data = sum(self.tasks[task_id].data_size for task_id in self.completed_tasks)

        # 完成率
        if not hasattr(self, 'completed_tasks'):
            self.completed_tasks = set()
        completion_rate = len(self.completed_tasks) / self.n_tasks

        # 通信成功率
        if self.algorithm_name and 'Independent' in self.algorithm_name:
            # Independent算法不使用通信概念
            comm_success_rate = None
        elif self.algorithm_name and (self.algorithm_name in ['IPPO']):
            comm_success_rate = "完全通信"
        elif self.episode_stats['communication_attempts'] > 0:
            # 其他算法计算实际通信成功率
            comm_success_rate = 1.0 - (self.episode_stats['communication_failures'] /
                                    self.episode_stats['communication_attempts'])
        else:
            comm_success_rate = 1.0

        # 平均任务完成时间
        avg_completion_time = 0.0
        if self.episode_stats['task_completion_times']:
            avg_completion_time = np.mean(self.episode_stats['task_completion_times'])

        # 冲突的任务个数
        # 遍历所有任务的选择记录
        conflict_count = 0
        for _, selected_uavs in self.task_selection_record.items():
            # 若超过1架无人机选择该任务，判定为冲突
            if len(selected_uavs) >= 2:
                conflict_count += 1

        summary = {
            'total_tasks_completed': self.episode_stats['total_tasks_completed'],
            'completion_rate': completion_rate,
            'total_data': total_data,
            'conflicted_tasks': conflict_count,
            'total_energy_consumed': self.episode_stats['total_energy_consumed'],  # 单位：kJ
            'total_weighted_data': self.episode_stats['total_weighted_data'],
            'efficiency': efficiency,
            'episode_length': self.current_step,
            'remaining_battery': [uav.battery for uav in self.uavs],
            'communication_success_rate': comm_success_rate,
            'average_completion_time': avg_completion_time,
            'task_completion_times': self.episode_stats['task_completion_times'].copy(),
            'uav_trajectories': [traj.copy() for traj in self.episode_stats['uav_trajectories']]
        }

        return summary



class UAV:
    """UAV类"""

    def __init__(self, uav_id: int, initial_position: Tuple[float, float], config):
        """
        初始化UAV

        Args:
            uav_id: UAV ID
            initial_position: 初始位置
            config: 配置对象
        """
        self.id = uav_id
        self.config = config

        # 物理模型
        self.energy_model = EnergyModel(config)
        self.physics = UAVPhysics(config)

        # 状态变量
        self.position = list(initial_position)
        self.battery = config.INITIAL_BATTERY
        self.current_task_id = -1
        self.task_progress = 0.0

        # 统计信息
        self.total_energy_consumed = 0.0
        self.uav_result = {
            'uav_id': self.id,
            'action': -1,
            'energy_consumed': 0.0,
            'task_completed': False,
            'collecting_data': False,
            'invalid_choice': False  # 是否选择了已完成/任务已被其他UAV占用的任务
        }

    def reset(self, position: Tuple[float, float]):
        """
        重置UAV状态

        Args:
            position: 重置位置
        """
        self.position = list(position)
        self.battery = self.config.INITIAL_BATTERY
        self.current_task_id = -1
        self.task_progress = 0.0
        self.total_energy_consumed = 0.0
        self.uav_result = {
            'uav_id': self.id,
            'action': -1,
            'energy_consumed': 0.0,
            'task_completed': False,
            'collecting_data': False,
            'invalid_choice': False  # 是否选择了已完成/任务已被其他UAV占用的任务
        }

    def step(self, action: int, tasks: List[Task], current_step: int) -> Dict:
        """
        执行一步动作

        Args:
            action: 动作ID
            tasks: 任务列表
            current_step: 当前时间步

        Returns:
            result: 执行结果字典
        """
        step_result = {
            'uav_id': self.id,
            'action': action,
            'energy_consumed': 0.0,
            'task_completed': False,
            'collecting_data': False,
            'invalid_choice': False  # 是否选择了已完成/任务已被其他UAV占用的任务
        }

        before_battery = self.battery

        # 执行动作
        if 0 <= action < len(tasks):  # 选择任务
            target_task = tasks[action]
            
            # 不管怎么样，就近似认为第一个step一定是飞向任务、且1s无论如何只用来飞行
            self.current_task_id = target_task.id
            self.position, _, _ = self.physics.calculate_movement(self.position, target_task.position)
            step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_flying')
            # print(f"[DEBUG] UAV {self.id} 正在向任务 {target_task.id} 移动,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
            

        elif action == len(tasks):  # 继续任务
            target_task = tasks[self.current_task_id]
            

            if self.physics.is_at_position(self.position, target_task.position):
                # 已经在任务位置，检查任务状态并收集数据
                # 1. 任务还未开始，且没有被其他UAV占用，开始收集
                if target_task.status == 'not_started' and target_task.completed_uav == -1:
                    # 这是任务状态更新
                    target_task.start_collection(self.id)
                    # 这是无人机状态更新
                    self.current_task_id = target_task.id
                    self.task_progress = target_task.update_progress()
                    # print(f"[DEBUG] UAV {self.id} 发现任务 {target_task.id} 可以收集，开始收集数据,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
                    
                    # 这是step结果更新
                    step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_collecting_data')
                    step_result['collecting_data'] = True
                
                # 2. 任务已经开始，且正是自己在收集数据
                elif target_task.status == 'in_progress' and target_task.completed_uav == self.id:
                    self.task_progress = target_task.update_progress()
                    # print(f"[DEBUG] UAV {self.id} 任务 {target_task.id} 当前step收集后进度 {self.task_progress},当前任务id{self.current_task_id},当前任务进度{self.task_progress}")

                    step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_collecting_data')
                    step_result['collecting_data'] = True
                    # 如果这个step收集完了、再更新一下状态
                    if self.task_progress == 1.0:
                        target_task.complete_task(self.id, current_step)
                        self.current_task_id = -1
                        self.task_progress = 0.0
                        step_result['collecting_data'] = False
                        step_result['task_completed'] = True
                        # step_result['completed_task_id'] = completed_task_id  # 添加到返回结果中
                        # print(f"[DEBUG] UAV {self.id} 任务 {target_task.id} 收集完成,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
                        
                
                # 3. 任务已经开始，且是别人在做
                elif target_task.status == 'in_progress' and target_task.completed_uav != self.id:
                    self.current_task_id = -1
                    step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_hovering')
                    step_result['invalid_choice'] = True
                    # print(f"[DEBUG] UAV {self.id} 发现任务 {target_task.id} 正在被别人收集，发生冲突、保持悬停,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
                    

                # 4. 任务已经完成
                else:
                    # print('按理说这里应该是发现这个任务已经完成了，看一下实际上的状态：', target_task.status)
                    self.current_task_id = -1
                    step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_hovering')
                    step_result['invalid_choice'] = True
                    # print(f"[DEBUG] UAV {self.id} 发现任务 {target_task.id} 已经完成了，发生冲突、保持悬停,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
                    
            
            # 继续向目标移动
            else:
                self.position, _, _ = self.physics.calculate_movement(self.position, target_task.position)
                step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_flying')
                # print(f"[DEBUG] UAV {self.id} 正在向任务 {target_task.id} 移动,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
                
                    
        else:
            # 没有当前任务或任务已完成，设为悬停
            step_result['energy_consumed'] = self.energy_model.calculate_energy_consumption('is_hovering')
            # print(f"[DEBUG] UAV {self.id} 没有当前任务，进入悬停模式,当前任务id{self.current_task_id},当前任务进度{self.task_progress}")
            

        # 更新总能耗和电量
        if step_result['energy_consumed'] > before_battery:
            step_result['energy_consumed'] = before_battery
        self.total_energy_consumed += step_result['energy_consumed']
        self.battery -= step_result['energy_consumed']
        
        
        return step_result

    # 飞行的能耗及位置更新
    def update_position_and_energy(self, uav_state: Dict) -> Tuple[float, float]:
        """
        更新位置
        uav_state: UAV状态字典
                - is_flying: 是否在飞行
                - is_hovering: 是否在悬停
                - is_collecting_data: 是否在收集数据

        Returns:
            energy_consumed: 消耗的能量
            distance_moved: 移动距离
        """
        if uav_state == 'is_flying':
            # 计算移动
            self.position, distance_moved, _ = self.physics.calculate_movement(
                self.position, self.current_task.position
            )
            
            self.position = new_position
            # 计算移动能耗 - 修复：使用实际移动速度而不是距离
            if distance_moved > 0:
                energy_consumed = self.energy_model.calculate_energy_consumption('is_flying')

        elif uav_state == 'is_hovering':
            # 计算悬停能耗
            energy_consumed = self.energy_model.calculate_propulsion_power()
            return energy_consumed, 0.0

        elif uav_state == 'is_collecting_data':
            # 计算悬停+收集能耗
            energy_consumed = self.energy_model.calculate_hovering_power()
            return energy_consumed, distance_moved


    def get_state_info(self) -> Dict:
        """
        获取无人机自身的全部状态信息

        Returns:
            state_info: 状态信息字典
        """
        return {
            'id': self.id,
            'position': list(self.position),
            'battery': self.battery,
            'current_task_id': self.current_task_id,
            'task_progress': self.task_progress,
            'total_energy_consumed': self.total_energy_consumed
        }
