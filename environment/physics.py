"""
@Time    : 2025/7/3 13:48
@Author  : liumengdie_517
@Email   : butterflyzoe@163.com
@File    : physics.py
"""
# !/usr/bin/env python3
"""
environment/physics.py
UAV物理模型，包含详细的能耗计算
"""

import math
import numpy as np
from typing import Dict, Tuple


class EnergyModel:
    """
    详细能耗模型
    基于旋翼无人机的物理公式
    """

    def __init__(self, config=None):
        """初始化能耗模型参数"""
        if config is None:
            from config.config import Config
            config = Config

        # 旋翼无人机物理参数
        self.v_tip = config.V_TIP  # 桨叶尖速度 m/s
        self.v_0 = config.V_0  # 悬停时平均诱导速度 m/s
        self.d_0 = config.D_0  # 机身阻力比
        self.s = config.S  # 旋翼实度
        self.rho = config.RHO  # 空气密度 kg/m³
        self.A = config.A  # 旋翼圆盘面积 m²
        self.P_0 = config.P_0  # 桨叶轮廓功率常数
        self.P_1 = config.P_1  # 悬停诱导功率常数

        # 运动相关参数
        self.c_d = config.C_D  # 轮廓阻力系数
        self.omega = config.OMEGA  # 桨叶角速度 rad/s
        self.R = config.R  # 旋翼半径 m
        self.k = config.K  # 诱导功率增量相关因子
        self.W = config.W  # UAV重量 N

        # 通信功率
        self.P_comm = config.P_COMM  # 通信功率 W
        
        # 能耗缩放因子
        self.ENERGY_SCALE = config.ENERGY_SCALE  

    def calculate_propulsion_power(self) -> float:
        """
        计算推进功率 (基于公式1)

        Args:
            velocity: 飞行速度 m/s

        Returns:
            power: 推进功率 W
        """
        velocity = 25

        # 轮廓功率
        P_profile = self.P_0 * (1 + (3 * velocity ** 2 / self.v_tip ** 2))

        # 机身阻力功率
        P_fuselage = 0.5 * self.d_0 * self.rho * self.A * self.s * velocity ** 3 

        # 诱导功率
        P_induced = self.P_1 * math.sqrt((math.sqrt(1.0 + (velocity ** 4) / (4.0 * self.v_0 ** 4)) - (velocity ** 2) / (2.0 * self.v_0 ** 2)))

        P_propulsion = P_profile + P_fuselage + P_induced
        return P_propulsion

    def calculate_hovering_power(self) -> float:
        """
        计算悬停功率 (基于公式2)

        Returns:
            power: 悬停功率 W
        """
        return self.P_0 + self.P_1

    def calculate_communication_power(self) -> float:
        """
        计算通信功率

        Returns:
            power: 通信功率 W
        """
        return self.P_comm

    def calculate_energy_consumption(self, uav_state: Dict) -> float:
        """
        计算总能耗 - 根据UAV状态选择对应的能耗模式

        Args:
            uav_state: UAV状态字典
                - is_flying: 是否在飞行
                - is_hovering: 是否在悬停
                - is_collecting_data: 是否在收集数据

        Returns:
            energy: 消耗的能量
        """
        if uav_state == 'is_flying':
            # 情况1：飞行能耗
            energy = self.calculate_propulsion_power()

        elif uav_state == 'is_collecting_data':
            # 情况2：悬停+数据收集 (悬停功率 + 通信功率)
            hover_power = self.calculate_hovering_power()
            comm_power = self.calculate_communication_power()
            energy = hover_power + comm_power

        elif uav_state == 'is_hovering':
            # 情况3：纯悬停
            energy = self.calculate_hovering_power()

        else:
            # 其他情况（理论上不应该发生）
            energy = 0.0

        return energy * self.ENERGY_SCALE


class UAVPhysics:
    """
    UAV物理运动模型
    简化的匀速飞行模型
    """

    def __init__(self, config=None):
        """初始化物理参数"""
        if config is None:
            from config.config import Config
            config = Config

        self.flight_speed = config.FLIGHT_SPEED
        self.task_reach_threshold = config.TASK_REACH_THRESHOLD

    def calculate_movement(self, current_position: Tuple[float, float],
                           target_position: Tuple[float, float]
                           ) -> Tuple[Tuple[float, float], float, bool]:
        """
        计算UAV移动

        Args:
            current_position: 当前位置 (x, y)
            target_position: 目标位置 (x, y) 或 None

        Returns:
            new_position: 新位置 (x, y)
            distance_moved: 移动距离
            reached_target: 是否到达目标
        """
        # 计算到目标的距离和方向
        dx = target_position[0] - current_position[0]
        dy = target_position[1] - current_position[1]
        distance_to_target = np.sqrt(dx ** 2 + dy ** 2)

        if distance_to_target <= self.task_reach_threshold:
            # 已经在目标点附近
            return target_position, distance_to_target, True
        elif distance_to_target <= self.flight_speed:
            # 这一步就能到达目标
            return target_position, distance_to_target, True
        else:
            # 按固定速度向目标移动
            direction_x = dx / distance_to_target
            direction_y = dy / distance_to_target

            new_x = current_position[0] + direction_x * self.flight_speed
            new_y = current_position[1] + direction_y * self.flight_speed

            return (new_x, new_y), self.flight_speed, False

    def is_at_position(self, current_position: Tuple[float, float],
                       target_position: Tuple[float, float]) -> bool:
        """
        检查是否在目标位置

        Args:
            current_position: 当前位置
            target_position: 目标位置

        Returns:
            at_position: 是否在目标位置
        """
        distance = np.sqrt(
            (current_position[0] - target_position[0]) ** 2 +
            (current_position[1] - target_position[1]) ** 2
        )

        return distance <= self.task_reach_threshold


def calculate_distance(pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
    """
    计算两点间欧氏距离

    Args:
        pos1: 位置1 (x, y)
        pos2: 位置2 (x, y)

    Returns:
        distance: 欧氏距离
    """
    return np.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)