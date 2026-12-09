"""책 전체가 쓰는 기본 작업 공간 (02-2와 같은 배치)."""
CUBE_SIZE = 0.05
BLOCKS = {  # 이름: (중심 위치 [m], 색 RGB)
    "red_block": ([0.45, -0.30, CUBE_SIZE / 2], [0.8, 0.1, 0.1]),
    "green_block": ([0.55, -0.30, CUBE_SIZE / 2], [0.1, 0.7, 0.1]),
    "yellow_block": ([0.45, -0.45, CUBE_SIZE / 2], [0.9, 0.8, 0.1]),
}
TRAY = {"name": "blue_tray", "position": [0.55, 0.20, 0.005], "size": [0.20, 0.20, 0.01], "color": [0.1, 0.1, 0.8]}


# 03-2: 에피소드마다 블록 배치를 바꾼다. 트레이와 겹치지 않는 로봇 오른쪽 영역에 둔다
LAYOUT_X = (0.38, 0.62)
LAYOUT_Y = (-0.42, -0.08)
MIN_GAP_M = 0.10  # 블록 중심 사이 최소 거리. 벌린 손가락(8cm + 두께)이 옆 블록에 닿지 않게


def random_layout(seed: int) -> dict:
    """{블록 이름: (x, y, yaw_deg)} — 같은 seed면 같은 배치."""
    import math
    import random

    rng = random.Random(seed)
    placed = {}
    for name in BLOCKS:
        for _ in range(1000):
            x, y = rng.uniform(*LAYOUT_X), rng.uniform(*LAYOUT_Y)
            if all(math.dist((x, y), p[:2]) >= MIN_GAP_M for p in placed.values()):
                placed[name] = (round(x, 4), round(y, 4), round(rng.uniform(-45.0, 45.0), 1))
                break
    return placed


def fold_yaw(yaw_deg: float) -> float:
    """정육면체는 90도마다 같은 모양이므로 yaw를 -45~45도로 접는다."""
    return (yaw_deg + 45.0) % 90.0 - 45.0
