"""Robot Control API (책 02-4).

AI 모델과 하네스가 부르는 로봇 도구다. 모든 호출은 같은 순서를 거친다.
    1) 검증: 좌표·단위·작업 영역 (robots/validate.py)
    2) 실행: 백엔드 (Isaac Sim, 가짜 로봇, HTTP 원격 등)
    3) 기록: JSONL 실행 로그 (robots/action_log.py)
반환값은 JSON으로 바로 바꿀 수 있는 dict다. 06장에서 이 메서드들이 tool calling 도구가 된다.
"""
import time
from dataclasses import asdict

from .action_log import ActionLog
from .interface import ActionResult, RobotBackend
from .validate import check_joints, check_move


class RobotAPI:
    def __init__(self, backend: RobotBackend, log_path=None):
        self.backend = backend
        self.log = ActionLog(log_path)

    def get_state(self) -> dict:
        return asdict(self.backend.get_state())

    def move_to(self, x: float, y: float, z: float, yaw_deg: float = 0.0) -> dict:
        """손가락 끝 중앙(TCP)을 (x, y, z) [m]로 옮긴다. 그리퍼는 아래를 향하고 z축으로 yaw_deg만큼 돈다."""
        args = {"x": x, "y": y, "z": z, "yaw_deg": yaw_deg}
        return self._run("move_to", args, check_move(x, y, z, yaw_deg),
                         lambda: self.backend.move_to(float(x), float(y), float(z), float(yaw_deg)))

    def move_joints(self, q: list) -> dict:
        """팔 관절 7개를 각도 q [rad]로 옮긴다 (04-2). 관절 공간에서 움직이므로 손가락 끝 경로는 직선이 아니다."""
        q = list(q) if isinstance(q, (list, tuple)) else q
        return self._run("move_joints", {"q": q}, check_joints(q), lambda: self.backend.move_joints([float(v) for v in q]))

    def observe(self) -> dict:
        """카메라 RGB-D 관찰 (04-3). 백엔드가 카메라를 지원할 때만. 영상 자체는 로그에 남기지 않는다."""
        t = time.perf_counter()
        obs = self.backend.observe()
        self.log.write({"backend": self.backend.name, "action": "observe", "ok": True,
                        "elapsed_s": round(time.perf_counter() - t, 3)})
        return obs

    def grasp(self) -> dict:
        """그리퍼를 닫는다. 손가락 사이에 물체가 없으면 ok=False."""
        return self._run("grasp", {}, [], self.backend.grasp)

    def release(self) -> dict:
        """그리퍼를 연다."""
        return self._run("release", {}, [], self.backend.release)

    def home(self) -> dict:
        """준비 자세로 돌아가고 그리퍼를 연다."""
        return self._run("home", {}, [], self.backend.home)

    def _run(self, action, args, problems, execute) -> dict:
        t = time.perf_counter()
        if problems:
            result = ActionResult(ok=False, action=action, message="검증 실패: " + "; ".join(problems))
            out = {**result.to_dict(), "args": args, "rejected": True}
        else:
            result = execute()
            out = {**result.to_dict(), "args": args, "rejected": False}
        out["elapsed_s"] = round(time.perf_counter() - t, 3)
        self.log.write({"backend": self.backend.name, **out})
        return out
