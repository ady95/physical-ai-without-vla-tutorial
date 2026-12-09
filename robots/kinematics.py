"""Franka Panda 순기구학(FK)과 역기구학(IK) — numpy만 쓰는 교육용 구현 (책 03-1).

Isaac Sim 백엔드는 cuMotion을 쓴다. 이 모듈은 원리를 보이고, 시뮬레이터 없이도 FK·IK를 계산하기 위한 것이다.
DH 파라미터는 Franka 공식 문서의 modified DH(Craig) 표를 따른다.
    각 관절의 변환 = RotX(alpha) · TransX(a) · RotZ(theta) · TransZ(d)
플랜지(link8) 다음에 손(panda_hand)이 z축으로 -45도 돌아 붙고, 손가락 끝(TCP)은 손 z축으로 0.1034 m 앞이다.
"""
from __future__ import annotations

import math

import numpy as np

from . import franka

# (a, d, alpha) — 관절 1~7, 그리고 플랜지(theta=0 고정)
DH = [
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
]
FLANGE_D = 0.107
HAND_YAW = -math.pi / 4

# 관절 한계 [rad] (Franka 공식 사양)
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def dh_matrix(a, d, alpha, theta):
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -d * sa],
        [st * sa, ct * sa, ca, d * ca],
        [0.0, 0.0, 0.0, 1.0],
    ])


def rot_z(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def trans_z(d):
    m = np.eye(4)
    m[2, 3] = d
    return m


def fk_frames(q):
    """관절 1~7 좌표계와 손(hand), 손가락 끝(TCP)의 4x4 변환 목록 (로봇 받침 기준)."""
    T = np.eye(4)
    frames = []
    for (a, d, alpha), theta in zip(DH, q):
        T = T @ dh_matrix(a, d, alpha, theta)
        frames.append(T)
    hand = T @ trans_z(FLANGE_D) @ rot_z(HAND_YAW)
    tcp = hand @ trans_z(franka.TCP_OFFSET_M)
    return frames, hand, tcp


def fk(q, frame="tcp"):
    """관절 각도 7개 → 손(hand) 또는 손가락 끝(tcp)의 4x4 변환."""
    _, hand, tcp = fk_frames(q)
    return tcp if frame == "tcp" else hand


def jacobian(q, frame="tcp"):
    """기하 자코비안 6x7. 위 3행은 선속도, 아래 3행은 각속도. 관절 i는 자기 좌표계의 z축으로 돈다."""
    frames, hand, tcp = fk_frames(q)
    p_end = (tcp if frame == "tcp" else hand)[:3, 3]
    J = np.zeros((6, 7))
    for i, T in enumerate(frames):
        z, p = T[:3, 2], T[:3, 3]
        J[:3, i] = np.cross(z, p_end - p)
        J[3:, i] = z
    return J


def rotation_error(R_target, R_current):
    """R_current를 R_target으로 돌리는 회전을 축-각 벡터(rad)로."""
    R = R_target @ R_current.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(angle))
    return axis * angle


def ik(T_target, q_seed, frame="tcp", max_iters=300, damping=0.05, pos_tol=1e-4, rot_tol=1e-3):
    """감쇠 최소제곱(Damped Least Squares) IK. 반환: (관절 각도, 성공 여부, 반복 횟수)

    매 반복마다 현재 자세와 목표 자세의 차이(위치 3 + 회전 3)를 자코비안으로 관절 변화량으로 바꾼다.
        dq = J^T (J J^T + λ² I)^-1 · e
    λ(damping)는 특이 자세 근처에서 dq가 터지지 않게 막는다. 관절 한계는 매 반복 잘라 낸다.
    """
    q = np.clip(np.asarray(q_seed, float).copy(), Q_MIN, Q_MAX)
    for it in range(1, max_iters + 1):
        T = fk(q, frame)
        e = np.concatenate([T_target[:3, 3] - T[:3, 3], rotation_error(T_target[:3, :3], T[:3, :3])])
        if np.linalg.norm(e[:3]) < pos_tol and np.linalg.norm(e[3:]) < rot_tol:
            return q, True, it
        J = jacobian(q, frame)
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        q = np.clip(q + dq, Q_MIN, Q_MAX)
    return q, False, max_iters


def down_pose(x, y, z, yaw_deg=0.0):
    """그리퍼가 바닥을 향하고 z축으로 yaw만큼 돈 TCP 목표 자세 (4x4). Robot API의 move_to와 같은 약속."""
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])  # x축 180도 → yaw
    T[:3, 3] = [x, y, z]
    return T
