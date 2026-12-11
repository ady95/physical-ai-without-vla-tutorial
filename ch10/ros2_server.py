"""10-4. ROS 2 / MoveIt 2 백엔드를 02-4와 같은 HTTP Robot Control API로 연다.

moveit/moveit2:jazzy-release 컨테이너 안에서 실행합니다 (ch10/ros2/run_ros2.sh가 MoveIt과 함께 띄운다).
하네스 쪽 코드는 그대로 두고 주소만 바꾼다:
    python ch02/nl_move.py --mode replay --backend http --url http://127.0.0.1:8802

서버는 127.0.0.1에만 열린다. 인증이 없으므로 다른 PC에서는 SSH 터널을 쓴다 (02-4와 같다).
"""
import os

from backends.http import serve
from backends.ros2 import Ros2Backend
from backends.scene_spec import BLOCKS

HOST = os.getenv("ROBOT_HOST", "127.0.0.1")
PORT = int(os.getenv("ROBOT_PORT", "8802"))

# 가상 하드웨어에는 물체가 없다. 실제 로봇이라면 인식 모듈이 채울 자리에, 02-2 장면의 블록 배치를 고정값으로 넣는다
backend = Ros2Backend(objects={name: list(pos) for name, (pos, _) in BLOCKS.items()})
print("준비 자세로 이동:", backend.home().message, flush=True)
serve(backend, HOST, PORT)
