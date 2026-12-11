#!/bin/bash
# 10-4. MoveIt 2 (가상 하드웨어 Panda) + ROS 2 백엔드 HTTP 서버를 한 컨테이너에서 띄운다.
# 사용법: ./ch10/ros2/run_ros2.sh        (저장소 루트에서. 127.0.0.1:8802 에서 대기)
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
docker run --rm --network=host -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" -e ROBOT_PORT -e PYTHONPATH=/repo \
  -v "$REPO":/repo:ro moveit/moveit2:jazzy-release \
  bash -c "source /opt/ros/jazzy/setup.bash && (ros2 launch /repo/ch10/ros2/panda_mock.launch.py > /tmp/moveit.log 2>&1 &) && python3 /repo/ch10/ros2_server.py"
