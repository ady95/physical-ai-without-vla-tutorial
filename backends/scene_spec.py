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


# ---------------------------------------------------------------- 10장: 장면 종류
# default는 위의 블록 3개 + 파란 트레이. 10장의 장면은 물체마다 모양·크기·색이 다르다.
# Isaac Sim 백엔드는 시작할 때 모든 장면의 물체를 만들어 두고, 지금 장면에 없는 물체는 작업 공간 밖에 치워 둔다.
COLORS = {"red": [0.8, 0.1, 0.1], "blue": [0.1, 0.2, 0.85], "white": [0.92, 0.92, 0.92], "black": [0.12, 0.12, 0.12],
          "orange": [0.95, 0.5, 0.1], "purple": [0.5, 0.2, 0.7], "cyan": [0.1, 0.75, 0.8],
          "silver": [0.72, 0.72, 0.75], "green": [0.1, 0.7, 0.1]}
_S = CUBE_SIZE
SCENES = {
    "sort": {  # 10-1 물체 분류: 색 2가지 × 모양 2가지, 트레이 2개
        "objects": {"obj_1": {"shape": "cube", "size_m": [_S, _S, _S], "color": "red"},
                    "obj_2": {"shape": "cylinder", "size_m": [_S, _S, _S], "color": "blue"},
                    "obj_3": {"shape": "cube", "size_m": [_S, _S, _S], "color": "blue"},
                    "obj_4": {"shape": "cylinder", "size_m": [_S, _S, _S], "color": "red"}},
        "trays": {"white_tray": {"position": [0.50, 0.15, 0.005], "size": [0.16, 0.16, 0.01], "color": "white"},
                  "black_tray": {"position": [0.50, 0.34, 0.005], "size": [0.16, 0.16, 0.01], "color": "black"}},
    },
    "tower": {  # 10-2 크기 순 쌓기: 크기가 다른 정육면체 3개. 이름과 크기 순서는 관계가 없다
        "objects": {"orange_block": {"shape": "cube", "size_m": [0.05] * 3, "color": "orange"},
                    "purple_block": {"shape": "cube", "size_m": [0.065] * 3, "color": "purple"},
                    "cyan_block": {"shape": "cube", "size_m": [0.035] * 3, "color": "cyan"}},
        "trays": {},
    },
    "novel": {  # 10-3 Zero-shot: 앞 장에 없던 모양 (세운 원기둥, 긴 막대, 공)
        "objects": {"can": {"shape": "cylinder", "size_m": [0.06, 0.06, 0.10], "color": "silver"},
                    "stick": {"shape": "box", "size_m": [0.15, 0.03, 0.03], "color": "orange"},
                    "ball": {"shape": "sphere", "size_m": [0.05, 0.05, 0.05], "color": "green"}},
        "trays": {"blue_tray": {"position": TRAY["position"], "size": TRAY["size"], "color": "blue"}},
    },
}
OBJECT_MASS_KG = 0.1  # 10장 물체의 질량 (크기와 상관없이 같게 둔다)
BALL_ANGULAR_DAMPING = 3.0  # 공: 물리 엔진에는 구름 저항이 없어 한 번 구르면 멈추지 않는다 (10-3 준비에서 2.7m 굴러감)


def footprint_radius(info: dict) -> float:
    """위에서 본 물체를 감싸는 원의 반지름."""
    dx, dy, _ = info["size_m"]
    return (dx * dx + dy * dy) ** 0.5 / 2 if info["shape"] in ("cube", "box") else max(dx, dy) / 2


def fold_yaw_shape(shape: str, yaw_deg: float) -> float:
    """모양마다 같은 모습이 되풀이되는 각도로 yaw를 접는다. 원기둥과 공은 yaw가 의미 없어 0."""
    if shape == "cube":
        return fold_yaw(yaw_deg)
    if shape == "box":
        return (yaw_deg + 90.0) % 180.0 - 90.0
    return 0.0


def scene_layout(scene: str, seed: int) -> dict:
    """10장 장면의 {물체 이름: (x, y, yaw_deg)}. 물체 사이는 두 반지름 + 5cm(벌린 손가락 여유) 이상 띄운다."""
    import math
    import random

    if scene == "default":
        return random_layout(seed)
    rng = random.Random(f"{scene}-{seed}")
    placed = {}
    objs = SCENES[scene]["objects"]
    for name, info in objs.items():
        r = footprint_radius(info)
        for _ in range(5000):
            x, y = rng.uniform(*LAYOUT_X), rng.uniform(*LAYOUT_Y)
            if all(math.dist((x, y), p[:2]) >= r + footprint_radius(objs[n]) + 0.05 for n, p in placed.items()):
                yaw = {"cube": rng.uniform(-45.0, 45.0), "box": rng.uniform(-90.0, 90.0)}.get(info["shape"], 0.0)
                placed[name] = (round(x, 4), round(y, 4), round(yaw, 1))
                break
        else:
            raise RuntimeError(f"{scene} seed {seed}: {name}을 놓을 자리를 찾지 못했습니다")
    return placed
