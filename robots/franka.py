"""Franka Panda 신체 정보 (책 02-4, 05-1에서 확장).

값의 출처
- READY_JOINTS: Isaac Sim 공식 franka 쌓기 예제의 준비 자세
- TCP_OFFSET_M: cuMotion franka 설정(robot.xrdf) 기준 panda_hand 원점 → 손가락 끝 (hand z축 방향 0.1034 m)
"""
NAME = "Franka Panda"
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]
READY_JOINTS = [0.012, -0.5686, 0.0, -2.8102, 0.0, 3.0366, 0.741, 0.04, 0.04]

TCP_OFFSET_M = 0.1034  # 손 원점에서 두 손가락 끝 중앙까지
GRIPPER_MAX_WIDTH_M = 0.08  # 완전히 연 두 손가락 간격
GRASP_MIN_WIDTH_M = 0.005  # 닫은 뒤 이보다 좁으면 잡은 물체가 없다고 본다

# 손가락 끝(TCP)이 갈 수 있는 작업 영역 [m]. 로봇 받침 중심이 원점, x 앞, y 로봇 왼쪽, z 위
WORKSPACE = {
    "x": (0.25, 0.75),
    "y": (-0.55, 0.55),
    "z": (0.015, 0.60),  # 바닥 위 1.5cm 아래로는 내려가지 않는다
}
