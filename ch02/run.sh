#!/bin/bash
# Isaac Sim 6.2 컨테이너에서 이 폴더의 파이썬 스크립트를 실행합니다 (책 02-1, 02-2, 02-4).
# 저장소 루트는 /repo 로 읽기 전용 마운트되어 robots/, backends/ 패키지를 import할 수 있습니다.
# 사용법: ./run.sh franka_workspace.py
#        Robot API 서버(02-4): ./run.sh robot_server.py
#        영상 프레임 저장: RECORD=1 ./run.sh franka_workspace.py
# 사전 준비(02-1 4단계): 캐시 폴더 생성 + sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub
#                      mkdir -p out && sudo chown 1234:1234 out
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
docker run --rm --entrypoint bash --gpus all --network=host \
  -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" -e RECORD -e ROBOT_PORT -e PYTHONPATH=/repo \
  -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
  -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
  -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
  -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
  -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
  -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
  -v ~/.cache/ov/hub:/var/cache/hub:rw \
  -v "$HERE":/work \
  -v "$HERE/..":/repo:ro \
  -u 1234:1234 \
  nvcr.io/nvidia/isaac-sim:6.2.0 \
  -c "./python.sh /work/$1"
