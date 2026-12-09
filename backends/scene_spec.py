"""책 전체가 쓰는 기본 작업 공간 (02-2와 같은 배치)."""
CUBE_SIZE = 0.05
BLOCKS = {  # 이름: (중심 위치 [m], 색 RGB)
    "red_block": ([0.45, -0.30, CUBE_SIZE / 2], [0.8, 0.1, 0.1]),
    "green_block": ([0.55, -0.30, CUBE_SIZE / 2], [0.1, 0.7, 0.1]),
    "yellow_block": ([0.45, -0.45, CUBE_SIZE / 2], [0.9, 0.8, 0.1]),
}
TRAY = {"name": "blue_tray", "position": [0.55, 0.20, 0.005], "size": [0.20, 0.20, 0.01], "color": [0.1, 0.1, 0.8]}
