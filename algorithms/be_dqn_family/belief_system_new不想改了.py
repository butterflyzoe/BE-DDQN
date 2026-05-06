# algorithms/be_dqn_family/belief_system.py
"""
BeliefSystem - 修正版（向后兼容）
保持：
 - update_with_real_observation(neighbor_id, comm_data)
 - predict_without_observation(neighbor_id)
 - estimate_neighbor_task_selection(neighbor_id, available_tasks=None)
 - get_neighbor_state_estimate(neighbor_id)
 - reset_beliefs()
 - update_time(current_time)
"""

import numpy as np
import math
from typing import Dict, Tuple, Optional, List, Any
from scipy.stats import multivariate_normal

class BeliefSystem:
    def __init__(self, n_uavs: int, action_dim: int = 43, task_locations=None, map_size=(1000, 1000),
                 preserve_history_on_reset: bool = False):
        # 基本参数（和你原来的一致）
        self.n_uavs = n_uavs
        self.action_dim = action_dim
        self.current_time = 0.0
        self.map_size = map_size
        self.task_locations = task_locations if task_locations is not None else []
        self.position_task_sigma = 150.0
        self.task_transition_matrix = np.ones((action_dim, action_dim)) * 0.01
        np.fill_diagonal(self.task_transition_matrix, 0.8)

        # 运动/不确定性/置信度参数（可调）
        self.v_max = 25.0
        self.variance_increment = 5.0
        self.lambda_decay = 0.05

        # reset 策略
        self.preserve_history_on_reset = preserve_history_on_reset

        # 邻居信念字典（每个 neighbor 一个条目）
        self.neighbor_beliefs: Dict[int, Dict[str, Any]] = {}
        for neighbor_id in range(n_uavs):
            self.neighbor_beliefs[neighbor_id] = self._create_initial_belief()

    def _create_initial_belief(self):
        return {
            'position': {
                'mean': np.array([self.map_size[0] / 2.0, self.map_size[1] / 2.0]),
                'covariance': np.eye(2) * 100.0,
                'velocity': np.zeros(2)
            },
            'position_history': [],
            'action_history': [],
            'task_preference': {
                'alpha': np.ones(self.action_dim) * 1.0,
                'total_observations': 0.0
            },
            'current_task': None,
            'task_history': [],
            'task_duration': {},
            'last_comm_time': 0.0,
            'consecutive_failures': 0,
            'confidence': 1.0,
            'task_position_model': {}
        }

    # ---------- 时间同步接口 ----------
    def update_time(self, current_time: float):
        """外部调用，保证 belief_system 的 current_time 与环境一致"""
        self.current_time = float(current_time)

    # ---------- 实际观测更新 ----------
    def update_with_real_observation(self, neighbor_id: int, comm_data: Dict):
        """
        当通信成功时调用，用真实 comm 更新信念
        comm_data 预期包含 keys: 'position', 'last_action_task', 'step_idx'
        """
        position = comm_data.get('position', None)
        action = comm_data.get('last_action_task', None)
        current_time = comm_data.get('step_idx', self.current_time)
        # 同步时间（优先使用 step_idx）
        self.update_time(current_time)

        belief = self.neighbor_beliefs[neighbor_id]

        # dt = time since last observed comm (use last_comm_time)
        dt = max(0.0, self.current_time - belief.get('last_comm_time', self.current_time))

        # 位置更新
        if position is not None:
            observed_position = np.array(position)
            if belief['position_history']:
                last_pos, last_time = belief['position_history'][-1]
                if dt > 0:
                    velocity = (observed_position - last_pos) / max(1e-6, (self.current_time - last_time))
                    alpha = 0.7
                    belief['position']['velocity'] = alpha * velocity + (1 - alpha) * belief['position']['velocity']
            belief['position']['mean'] = observed_position
            belief['position']['covariance'] = np.eye(2) * 10.0
            belief['position_history'].append((observed_position, self.current_time))
            if len(belief['position_history']) > 50:
                belief['position_history'] = belief['position_history'][-50:]

        # 动作/任务更新
        belief['action_history'].append(action)
        if len(belief['action_history']) > 100:
            belief['action_history'] = belief['action_history'][-100:]

        if action is not None and action >= 0 and action < 40:
            belief['current_task'] = action
            belief['task_history'].append((self.current_time, action))
            # 持续时间
            if action in belief['task_duration']:
                belief['task_duration'][action]['count'] += 1
                belief['task_duration'][action]['total_time'] += dt
            else:
                belief['task_duration'][action] = {'count': 1, 'total_time': dt}
            # Dirichlet 更新
            belief['task_preference']['alpha'][action] += 1.0
            belief['task_preference']['total_observations'] += 1.0
            # 任务位置模型更新
            if action not in belief['task_position_model']:
                belief['task_position_model'][action] = {
                    'positions': [],
                    'mean': belief['position']['mean'],
                    'covariance': np.eye(2) * 100.0
                }
            positions = belief['task_position_model'][action]['positions']
            positions.append(belief['position']['mean'])
            if len(positions) >= 2:
                arr = np.array(positions)
                mean = np.mean(arr, axis=0)
                cov = np.cov(arr.T) + np.eye(2) * 1e-6
                belief['task_position_model'][action]['mean'] = mean
                belief['task_position_model'][action]['covariance'] = cov

        # 通信状态恢复
        belief['last_comm_time'] = self.current_time
        belief['consecutive_failures'] = 0
        belief['confidence'] = 1.0

        return belief

    # ---------- 预测更新：通信失败时调用 ----------
    def predict_without_observation(self, neighbor_id: int):
        """
        依据现有信念预测到当前时间点（使用 self.current_time）。
        注意：调用方必须先 set/update current_time（即调用 update_time）。
        """
        belief = self.neighbor_beliefs[neighbor_id]
        dt = max(0.0, self.current_time - belief.get('last_comm_time', self.current_time))

        # 1) 位置线性外推
        mean = belief['position']['mean']
        velocity = belief['position']['velocity']
        cov = belief['position']['covariance']
        predicted_mean = mean + velocity * dt
        predicted_mean[0] = max(0.0, min(self.map_size[0], predicted_mean[0]))
        predicted_mean[1] = max(0.0, min(self.map_size[1], predicted_mean[1]))

        speed = np.linalg.norm(velocity)
        uncertainty_factor = 1.0 + min(2.0, speed * dt / 50.0)
        predicted_covariance = cov * uncertainty_factor + np.eye(2) * self.variance_increment * dt

        belief['position']['mean'] = predicted_mean
        belief['position']['covariance'] = predicted_covariance

        # 2) 置信度非线性衰减（观测越多，衰减越慢）
        total_obs = belief['task_preference']['total_observations']
        base_decay = self.lambda_decay * (1.0 - min(0.5, total_obs / 100.0))
        time_factor = 1.0 + 0.2 * math.log(1.0 + dt / 5.0) if dt > 0 else 1.0
        decay_factor = base_decay * time_factor
        min_confidence = 0.05 if total_obs <= 5 else 0.3 + min(0.4, total_obs / 100.0)
        belief['confidence'] = max(min_confidence, belief['confidence'] * math.exp(-decay_factor * dt))

        # 3) 任务推断（在断开一段时间后进行）
        if dt > 3.0:
            inferred_task = self._infer_current_task(neighbor_id)
            if inferred_task is not None:
                belief['current_task'] = inferred_task
                belief['task_history'].append((self.current_time, inferred_task))

        belief['consecutive_failures'] += 1
        return belief

    # ---------- 内部任务推断 ----------
    def _infer_current_task(self, neighbor_id: int) -> Optional[int]:
        belief = self.neighbor_beliefs[neighbor_id]
        current_position = belief['position']['mean']

        # 当没有足够观测时，优先返回最近任务（if any）
        if belief['task_preference']['total_observations'] < 3:
            if belief['task_history']:
                return belief['task_history'][-1][1]
            return None

        # 位置打分
        position_scores = np.ones(self.action_dim) * 0.01
        if self.task_locations:
            for task_id, task_loc in enumerate(self.task_locations[:40]):
                if task_id >= 40:
                    break
                dist = np.linalg.norm(current_position - np.array(task_loc))
                position_scores[task_id] = np.exp(-0.5 * (dist / self.position_task_sigma) ** 2)

        # 使用任务位置模型
        for task_id in range(40):
            if task_id in belief['task_position_model']:
                task_model = belief['task_position_model'][task_id]
                if len(task_model.get('positions', [])) >= 2:
                    try:
                        density = multivariate_normal.pdf(current_position, mean=task_model['mean'],
                                                         cov=task_model['covariance'])
                        position_scores[task_id] = max(position_scores[task_id], density * 100.0)
                    except Exception:
                        pass

        # 偏好分数
        alpha = belief['task_preference']['alpha'][:40]
        pref_scores = alpha / (np.sum(alpha) + 1e-12)

        # 转换矩阵分数
        trans_scores = np.ones(40) * 0.1
        if belief['current_task'] is not None and 0 <= belief['current_task'] < 40:
            trans_scores = self.task_transition_matrix[belief['current_task'], :40]

        # 持续时间分数
        duration_scores = np.ones(40) * 0.1
        for tid in range(40):
            if tid in belief['task_duration']:
                avg_dur = belief['task_duration'][tid]['total_time'] / max(1.0, belief['task_duration'][tid]['count'])
                duration_scores[tid] = min(1.0, avg_dur / 10.0)

        # 历史分数
        history_scores = np.ones(40) * 0.1
        for _, t in belief['task_history'][-10:]:
            if t < 40:
                history_scores[t] += 0.2

        # 权重由置信度调节（置信度越低，位置权重相对提升）
        confidence = belief.get('confidence', 0.5)
        w_position = 0.3 + 0.2 * (1.0 - confidence)
        w_pref = 0.2 * confidence
        w_trans = 0.2 * confidence
        w_dur = 0.1
        w_hist = 0.2

        final_scores = (w_position * position_scores +
                        w_pref * pref_scores +
                        w_trans * trans_scores +
                        w_dur * duration_scores +
                        w_hist * history_scores)

        best = int(np.argmax(final_scores))
        if final_scores[best] < 0.08:
            return None
        return best

    # ---------- 返回邻居估计状态（供外部构建估计消息使用） ----------
    def get_neighbor_state_estimate(self, neighbor_id: int) -> Dict[str, Any]:
        belief = self.neighbor_beliefs[neighbor_id]
        time_since_last = self.current_time - belief.get('last_comm_time', self.current_time)
        last_action = belief['action_history'][-1] if belief['action_history'] else None
        position_variance = np.trace(belief['position']['covariance']) / 2.0
        return {
            'estimated_position': tuple(belief['position']['mean']),
            'position_variance': float(position_variance),
            'confidence': float(belief.get('confidence', 0.0)),
            'current_task': belief.get('current_task'),
            'communication_success': belief.get('consecutive_failures', 0) == 0,
            'consecutive_failures': int(belief.get('consecutive_failures', 0)),
            'time_since_last_comm': float(time_since_last),
            'last_action': last_action
        }

    # ---------- 任务选择估计 (外部调用) ----------
    def estimate_neighbor_task_selection(self, neighbor_id: int, available_tasks: List[int] = None) -> Optional[int]:
        """
        估计邻居最可能选择的任务（更健壮的 debug 版本）
        """
        try:
            # 先获取 belief（必须第一步）
            belief = self.neighbor_beliefs[neighbor_id]

            # 计算基础诊断信息
            confidence = float(belief.get('confidence', 0.0))
            time_since = float(self.current_time - belief.get('last_comm_time', self.current_time))
            total_obs = float(belief.get('task_preference', {}).get('total_observations', 0.0))

            # 立即打印诊断（每次调用都会打印，便于追踪；可以后续根据需要注释）
            print(f"[DBG Belief] neighbor={neighbor_id} conf={confidence:.3f} time_since={time_since:.2f} total_obs={total_obs}", flush=True)

            # 放宽门槛：仅在极低置信度且无观测时放弃
            if confidence < 0.02 and total_obs < 1:
                print(f"[DBG Belief] neighbor={neighbor_id} -> skip: very low conf & no obs", flush=True)
                return None

            # 如果断开过久，放弃估计（阈值可调）
            if time_since > 60.0:
                print(f"[DBG Belief] neighbor={neighbor_id} -> skip: time_since {time_since:.1f}s > 60s", flush=True)
                return None

            # 如果当前任务存在且在可用任务中则优先返回
            if belief.get('current_task') is not None:
                ct = belief['current_task']
                if available_tasks is None or ct in available_tasks:
                    print(f"[DBG Belief] neighbor={neighbor_id} -> return current_task {ct}", flush=True)
                    return int(ct)

            # 尝试用推断结果
            inferred = self._infer_current_task(neighbor_id)
            if inferred is not None:
                if available_tasks is None or inferred in available_tasks:
                    print(f"[DBG Belief] neighbor={neighbor_id} -> return inferred {inferred}", flush=True)
                    return int(inferred)
                else:
                    print(f"[DBG Belief] neighbor={neighbor_id} inferred {inferred} not in available_tasks", flush=True)

            # fallback: 使用 task_preference 的最大项（即使不大，也作为最后备选）
            alpha = belief['task_preference']['alpha'][:40].astype(float) if hasattr(belief['task_preference']['alpha'], 'astype') else np.array(belief['task_preference']['alpha'][:40], dtype=float)
            if np.sum(alpha) > 0:
                candidate = int(np.argmax(alpha))
                if available_tasks is None or candidate in available_tasks:
                    print(f"[DBG Belief] neighbor={neighbor_id} -> fallback pref candidate {candidate}", flush=True)
                    return candidate
                else:
                    print(f"[DBG Belief] neighbor={neighbor_id} fallback candidate {candidate} not available", flush=True)

            # 最后打印一次状态并返回 None
            print(f"[DBG Belief] neighbor={neighbor_id} -> no estimate returned", flush=True)
            return None

        except Exception as e:
            # 捕获异常并打印堆栈，避免 silent failure
            import traceback
            print(f"[ERR Belief] neighbor={neighbor_id} exception in estimate_neighbor_task_selection: {e}", flush=True)
            traceback.print_exc()
            return None

    # ---------- reset ----------
    def reset_beliefs(self):
        if not self.preserve_history_on_reset:
            # 完全重置
            for k in range(self.n_uavs):
                self.neighbor_beliefs[k] = self._create_initial_belief()
            self.current_time = 0.0
        else:
            # 保留一部分历史（温和衰减）
            old = self.neighbor_beliefs
            self.neighbor_beliefs = {}
            for k, belief in old.items():
                nb = self._create_initial_belief()
                nb['position_history'] = belief.get('position_history', [])[-8:]
                nb['action_history'] = belief.get('action_history', [])[-16:]
                # 衰减alpha
                alpha = belief.get('task_preference', {}).get('alpha', np.ones(self.action_dim))
                nb['task_preference']['alpha'] = alpha * 0.95
                nb['task_preference']['total_observations'] = max(1.0, belief.get('task_preference', {}).get('total_observations', 0) * 0.95)
                nb['task_position_model'] = belief.get('task_position_model', {})
                self.neighbor_beliefs[k] = nb
            self.current_time = 0.0
