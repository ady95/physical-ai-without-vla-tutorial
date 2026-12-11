"""HTTP로 로봇 백엔드를 원격 호출한다 (책 02-4).

Isaac Sim은 컨테이너 안의 파이썬에서 돌고, AI 모델과 하네스는 다른 파이썬(다른 PC일 수도 있다)에서 돈다.
둘을 표준 라이브러리 HTTP + JSON으로 잇는다.

- HttpBackend: 하네스 쪽에서 쓰는 백엔드. RobotBackend와 같은 메서드를 가진다.
- serve(): 시뮬레이터 쪽. 요청은 큐에 넣고, 시뮬레이션은 메인 스레드에서만 진행한다.
"""
import json
import queue
import threading
import time
from dataclasses import asdict
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from robots.interface import ActionResult, RobotState

ACTIONS = ("get_state", "move_to", "move_joints", "grasp", "release", "home", "reset", "observe", "annotate", "shutdown",
           "disturb", "configure")


class HttpBackend:
    name = "http"

    def __init__(self, url="http://127.0.0.1:8800", timeout_s=60.0):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s

    def _post(self, action, **kwargs):
        req = urllib.request.Request(f"{self.url}/{action}", data=json.dumps(kwargs).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read())

    def get_state(self):
        return RobotState(**self._post("get_state"))

    def move_to(self, x, y, z, yaw_deg):
        return ActionResult.from_dict(self._post("move_to", x=x, y=y, z=z, yaw_deg=yaw_deg))

    def move_joints(self, q):
        return ActionResult.from_dict(self._post("move_joints", q=list(q)))

    def observe(self):
        """카메라 관찰 dict (harness.observation.decode로 푼다)."""
        return self._post("observe")

    def grasp(self):
        return ActionResult.from_dict(self._post("grasp"))

    def release(self):
        return ActionResult.from_dict(self._post("release"))

    def home(self):
        return ActionResult.from_dict(self._post("home"))

    def reset(self, seed=0, scene=None):
        """장면을 seed 배치로 되돌린다 (03-2 실험 제어용). scene은 10장의 장면 이름."""
        kw = {"seed": seed} if scene in (None, "default") else {"seed": seed, "scene": scene}
        return ActionResult.from_dict(self._post("reset", **kw))

    def disturb(self, kind, **kw):
        """작업 도중 장면을 바꾼다 (06장 실험 제어용, AI 도구 아님)."""
        return ActionResult.from_dict(self._post("disturb", kind=kind, **kw))

    def configure(self, **opts):
        """서버 동작 설정 (06-2). idle_physics=False면 요청을 기다리는 동안 물리 엔진을 멈춘다."""
        return self._post("configure", **opts)

    def annotate(self, **info):
        """로봇은 움직이지 않고 서버에 표시할 정보(AI 판단 등)만 보낸다. 영상 녹화용."""
        return self._post("annotate", **info)

    def shutdown(self):
        return self._post("shutdown")


def serve(backend, host="127.0.0.1", port=8800, idle=None, on_command=None):
    """backend를 HTTP로 연다. 메인 스레드에서 호출하고, shutdown 요청이 올 때까지 돌아온다.

    idle(): 요청이 없을 때 한 번씩 부른다 (시뮬레이션 한 스텝).
    on_command(action, kwargs): 명령 실행 직전에 부른다 (영상 녹화용 표시).
    """
    jobs = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            action = self.path.strip("/")
            if action not in ACTIONS:
                self.send_error(404, f"unknown action: {action}")
                return
            n = int(self.headers.get("Content-Length", 0))
            kwargs = json.loads(self.rfile.read(n) or b"{}")
            done = {"event": threading.Event()}
            jobs.put((action, kwargs, done))
            done["event"].wait()
            body = json.dumps(done["result"], ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"ROBOT_SERVER ready http://{host}:{port} backend={backend.name}", flush=True)
    running = True
    idle_physics = True  # 06-2: False면 요청을 기다리는 동안(모델이 추론하는 동안) 시뮬레이션을 멈춘다
    while running:
        try:
            action, kwargs, done = jobs.get_nowait()
        except queue.Empty:
            idle() if (idle and idle_physics) else time.sleep(0.005)
            continue
        if on_command:
            on_command(action, kwargs)
        if action == "shutdown":
            done["result"], running = {"ok": True}, False
        elif action == "annotate":  # hold_s가 있으면 그동안 로봇은 그대로 두고 시뮬레이션만 진행 (녹화용)
            for _ in range(int(float(kwargs.get("hold_s") or 0) * 60)):
                idle() if idle else None
            done["result"] = {"ok": True}
        elif action == "configure":
            if "idle_physics" in kwargs:
                idle_physics = bool(kwargs["idle_physics"])
            done["result"] = {"ok": True, "idle_physics": idle_physics}
        elif action == "get_state":
            done["result"] = asdict(backend.get_state())
        elif action == "observe":
            try:
                done["result"] = backend.observe()
            except Exception as e:  # noqa: BLE001
                done["result"] = {"ok": False, "message": f"관찰 실패: {e!r}"}
        else:
            try:
                done["result"] = getattr(backend, action)(**kwargs).to_dict()
            except Exception as e:  # 명령 하나가 실패해도 서버는 계속 돈다
                done["result"] = ActionResult(ok=False, action=action, message=f"백엔드 오류: {e!r}").to_dict()
        done["event"].set()
    httpd.shutdown()
