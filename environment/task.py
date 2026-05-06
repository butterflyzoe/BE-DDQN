"""
@Time    : 2025/7/3 13:48
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : task.py
"""
# !/usr/bin/env python3
"""
environment/task.py
任务类定义
"""

from typing import Tuple


class Task:
    """任务类"""

    def __init__(self, task_id: int, position: Tuple[float, float],
                 data_size: float, priority: int):
        """
        初始化任务

        Args:
            task_id: 任务ID (0-39)
            position: 任务位置坐标 (x, y)
            data_size: 数据大小 (MB)
            priority: 优先级 (1-5)
        """
        self.id = task_id
        self.position = position
        self.data_size = data_size  # MB
        self.priority = priority  # 1-5
        self.data_rate = 10.0  # MB/step 数据收集速率

        # 状态变量
        self.completed_uav = -1
        self.progress = 0.0  # 完成进度 [0, 1]
        self.status = "not_started"
        self.completion_time = -1  # 任务完成时间

    def start_collection(self, uav_id: int):
        """开始数据收集"""
        if self.status == "in_progress":
            print(f"任务 {self.id} 已进行中，无法重新开始")
            return
        if self.status == "completed":
            print(f"任务 {self.id} 已完成，无法重新开始")
            return
        self.status = "in_progress"
        self.completed_uav = uav_id

    def update_progress(self, dt: float = 1.0) -> float:
        """
        更新任务进度

        Args:
            dt: 时间步长

        Returns:
            self.progress: 更新后的进度
        """
        if self.status == "completed":
            print(f"任务 {self.id} 已完成，无法更新进度")
            return 0.0

        progress_increase = (self.data_rate * dt) / self.data_size
        self.progress += progress_increase
        self.progress = min(1.0, self.progress)

        return self.progress

    def complete_task(self, uav_id: int, current_step: int):
        """完成任务"""
        if self.status == "not_started":
            print(f"任务 {self.id} 还未开始，无法完成")
            return
        if self.status == "completed":
            print(f"任务 {self.id} 已完成，无法重新完成")
            return
        self.completed_uav = uav_id
        self.progress = 1.0
        self.status = "completed"
        self.completion_time = current_step

    def reset(self):
        """重置任务状态"""
        self.completed_uav = -1
        self.progress = 0.0
        self.status = "not_started"
        self.completion_time = -1 

    def get_weighted_value(self) -> float:
        """获取任务的加权价值"""
        return self.data_size * self.priority
    
    def get_info(self) -> dict:
        """获取任务信息"""
        return {
            'id': self.id,
            'position': self.position,
            'data_size': self.data_size,
            'priority': self.priority,
            'completed_uav': self.completed_uav,
            'progress': self.progress,
            'status': self.status
        }

    def __str__(self):
        return f"Task {self.id}: 位置{self.position}, 数据{self.data_size}MB, 优先级{self.priority}, {self.status}"

    def __repr__(self):
        return f"Task(id={self.id}, pos={self.position}, size={self.data_size}, priority={self.priority})"