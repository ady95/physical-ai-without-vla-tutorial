"""로봇 백엔드 인터페이스 (책 02-4).

AI 모델과 하네스는 이 인터페이스만 본다. 실제 로봇을 움직이는 쪽(Isaac Sim, MuJoCo, 실제 로봇)은
같은 메서드를 구현한 백엔드로 바꿔 끼운다. 단위는 모두 m, rad(관절), 도(yaw)다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol


@dataclass
class RobotState:
    tcp_position_m: list[float]  # 두 손가락 끝 중앙 [x, y, z]
    tcp_yaw_deg: float  # 그리퍼가 아래를 향한 채 z축으로 돈 각도
    gripper_width_m: float
    holding: bool  # 두 손가락 사이에 무언가 끼어 있는가
    joint_positions_rad: list[float]
    objects: dict[str, list[float]] = field(default_factory=dict)  # 시뮬레이터가 아는 물체 중심 위치
    sim_time_s: float = 0.0
    objects_yaw_deg: dict[str, float] = field(default_factory=dict)  # 물체의 z축 회전. 정육면체라 -45~45도로 접는다 (03-2)
    obstacles: dict[str, dict] = field(default_factory=dict)  # 06장: 고정 장애물 {이름: {"center_m": [..], "size_m": [..]}}
    objects_bbox_m: dict[str, dict] = field(default_factory=dict)  # 08장: 물체의 축 정렬 경계 상자 {이름: {"min_m", "max_m"}}
    objects_info: dict[str, dict] = field(default_factory=dict)  # 10장: {이름: {"shape", "size_m", "color", "tilt_deg"}}


@dataclass
class ActionResult:
    ok: bool
    action: str
    message: str = ""
    state: RobotState | None = None
    detail: dict = field(default_factory=dict)  # 백엔드별 부가 정보 (계획 시간, 위치 오차 등)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ActionResult":
        state = RobotState(**d["state"]) if d.get("state") else None
        return ActionResult(ok=d["ok"], action=d["action"], message=d.get("message", ""), state=state,
                            detail=d.get("detail", {}))


class RobotBackend(Protocol):
    name: str

    def get_state(self) -> RobotState: ...

    def move_to(self, x: float, y: float, z: float, yaw_deg: float) -> ActionResult: ...

    def grasp(self) -> ActionResult: ...

    def release(self) -> ActionResult: ...

    def move_joints(self, q: list) -> ActionResult: ...

    def home(self) -> ActionResult: ...
