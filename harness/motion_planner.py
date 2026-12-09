"""Motion Planner (책 03-1). numpy만 쓰는 교육용 구현으로, 시뮬레이터 없이 동작한다.

- joint_path : 두 관절 자세를 관절 공간에서 곧게 잇는다 (손가락 끝은 곡선을 그린다)
- line_path  : 손가락 끝을 작업 공간에서 직선으로 옮긴다 (경유점마다 IK)
- min_jerk   : 경로에 시간을 입힌다. 출발과 도착에서 속도·가속도가 0인 부드러운 시간 배분
- path_report: 경로가 직선에서 얼마나 벗어나는지, 그리퍼가 얼마나 기우는지 잰다

장애물 회피는 하지 않는다. 장애물이 있으면 cuMotion 같은 모션 플래너를 쓴다 (책 03-1 D 실험).
"""
from __future__ import annotations

import math

import numpy as np

from robots import kinematics as K


def joint_path(q_start, q_goal, n=100):
    q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
    return [q_start + (q_goal - q_start) * s for s in np.linspace(0.0, 1.0, n)]


def line_path(p_start, p_goal, q_seed, yaw_deg=0.0, n=100):
    """TCP를 p_start에서 p_goal까지 직선으로. 실패한 경유점이 있으면 None."""
    p_start, p_goal = np.asarray(p_start, float), np.asarray(p_goal, float)
    path, q = [], np.asarray(q_seed, float)
    for s in np.linspace(0.0, 1.0, n):
        q, ok, _ = K.ik(K.down_pose(*(p_start + (p_goal - p_start) * s), yaw_deg), q)  # 직전 해를 다음 시드로
        if not ok:
            return None
        path.append(q)
    return path


def min_jerk(n_steps):
    """0→1 시간 배분 (최소 저크). s(t) = 10t³ - 15t⁴ + 6t⁵"""
    t = np.linspace(0.0, 1.0, n_steps)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def retime(path, duration_s, dt=1 / 60):
    """경로(경유점 목록)를 duration_s 동안 dt 간격으로 따라갈 관절 목표 목록으로 바꾼다."""
    path = np.asarray(path)
    s = min_jerk(max(2, int(duration_s / dt) + 1)) * (len(path) - 1)
    i = np.minimum(np.floor(s).astype(int), len(path) - 2)
    frac = (s - i)[:, None]
    return path[i] * (1 - frac) + path[i + 1] * frac


def path_report(path, p_start, p_goal):
    tcp = np.array([K.fk(q)[:3, 3] for q in path])
    a, b = np.asarray(p_start, float), np.asarray(p_goal, float)
    u = (b - a) / np.linalg.norm(b - a)
    dev = [float(np.linalg.norm((p - a) - np.dot(p - a, u) * u)) for p in tcp]
    T0 = K.fk(path[0])
    tilt = [math.degrees(np.linalg.norm(K.rotation_error(T0[:3, :3], K.fk(q)[:3, :3]))) for q in path]
    return {
        "max_deviation_m": round(max(dev), 4),
        "tcp_path_length_m": round(float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))), 4),
        "max_tilt_deg": round(max(tilt), 1),
        "max_joint_step_rad": round(float(np.max(np.abs(np.diff(np.asarray(path), axis=0)))), 4),
    }
