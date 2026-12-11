"""ROS 2 / MoveIt 2 백엔드 (책 10-4). ROS 2 Jazzy와 MoveIt 2가 설치된 파이썬(예: moveit/moveit2 컨테이너)에서만 동작한다.

하네스가 보는 메서드(get_state, move_to, grasp, release, home)는 Isaac Sim 백엔드와 같다. 안에서 하는 일만 다르다.

    move_to  : MoveIt의 /compute_cartesian_path 서비스로 손(panda_hand)이 직선으로 움직이는 관절 궤적을 만들고,
               /execute_trajectory 액션으로 제어기에 보낸다. 직선 경로를 끝까지 만들지 못하면 움직이지 않는다
    grasp    : /panda_hand_controller/gripper_cmd 액션 (control_msgs/GripperCommand)으로 손가락을 닫는다
    release  : 같은 액션으로 연다
    home     : /panda_arm_controller/follow_joint_trajectory 액션으로 준비 자세(02-2와 같은 관절 각도)에 간다
    get_state: /joint_states 와 TF(panda_link0 → panda_hand)에서 손가락 끝 위치·yaw·그리퍼 간격을 읽는다

물체 위치는 이 백엔드가 알 수 없다. Isaac Sim은 시뮬레이터의 정답(GT)을 줬지만, 실제 로봇에서는 인식 모듈이
채워야 한다. 여기서는 생성자에 받은 objects를 그대로 돌려준다 (10-4 본문).
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from robots import franka
from robots.interface import ActionResult, RobotState

ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]
ARRIVE_TOL_M = 0.01  # Isaac Sim 백엔드와 같은 도착 기준
HOME_SPEED_RAD_S = 0.5  # home 궤적: 가장 많이 도는 관절이 이 속도로 움직이게 시간을 정한다


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


class Ros2Backend:
    name = "ros2_moveit"

    def __init__(self, objects: dict | None = None, timeout_s: float = 30.0):
        rclpy.init()
        self.node = Node("rah_robot_backend")
        self.timeout_s = timeout_s
        self.objects = dict(objects or {})  # 인식 결과가 들어갈 자리 (10-4에서는 고정값)
        self.joints: dict[str, float] = {}
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self.node)
        self.cartesian = self.node.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.execute = ActionClient(self.node, ExecuteTrajectory, "/execute_trajectory")
        self.gripper = ActionClient(self.node, GripperCommand, "/panda_hand_controller/gripper_cmd")
        self.arm = ActionClient(self.node, FollowJointTrajectory, "/panda_arm_controller/follow_joint_trajectory")
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()
        self.t0 = time.monotonic()
        self._wait_ready()

    # ------------------------------------------------------------ ROS 통신 도우미
    def _on_joints(self, msg: JointState):
        self.joints.update(dict(zip(msg.name, msg.position)))

    def _wait(self, future, what):
        t = time.monotonic()
        while not future.done():
            if time.monotonic() - t > self.timeout_s:
                raise TimeoutError(f"{what}: {self.timeout_s:.0f}초 안에 응답이 없습니다")
            time.sleep(0.005)
        return future.result()

    def _action(self, client, goal, what):
        handle = self._wait(client.send_goal_async(goal), what)
        if not handle.accepted:
            return None
        return self._wait(handle.get_result_async(), what).result

    def _wait_ready(self):
        ok = self.cartesian.wait_for_service(timeout_sec=60.0)
        for c in (self.execute, self.gripper, self.arm):
            ok &= c.wait_for_server(timeout_sec=60.0)
        t = time.monotonic()
        while (not all(j in self.joints for j in ARM_JOINTS) or not self.tf.can_transform(
                "panda_link0", "panda_hand", Time())) and time.monotonic() - t < 60.0:
            time.sleep(0.1)
        if not ok:
            raise RuntimeError("MoveIt move_group 또는 제어기가 준비되지 않았습니다")

    # ------------------------------------------------------------ 상태
    def tcp_pose(self):
        tr = self.tf.lookup_transform("panda_link0", "panda_hand", Time()).transform
        r = quat_to_matrix(tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w)
        hand = np.array([tr.translation.x, tr.translation.y, tr.translation.z])
        tcp = hand + r[:, 2] * franka.TCP_OFFSET_M  # 손 z축 방향으로 손가락 끝까지 (Isaac Sim 백엔드와 같다)
        return tcp, math.degrees(math.atan2(r[1, 0], r[0, 0]))

    def gripper_width(self):
        return float(sum(self.joints.get(j, 0.0) for j in FINGER_JOINTS))

    def get_state(self) -> RobotState:
        tcp, yaw = self.tcp_pose()
        width = self.gripper_width()
        q = [self.joints.get(j, 0.0) for j in ARM_JOINTS + FINGER_JOINTS]
        return RobotState(tcp_position_m=[round(float(v), 4) for v in tcp], tcp_yaw_deg=round(yaw, 1),
                          gripper_width_m=round(width, 4),
                          holding=franka.GRASP_MIN_WIDTH_M < width < franka.GRIPPER_MAX_WIDTH_M - 0.005,
                          joint_positions_rad=[round(float(v), 4) for v in q], objects=dict(self.objects),
                          sim_time_s=round(time.monotonic() - self.t0, 3))

    def _result(self, ok, action, message, **detail):
        return ActionResult(ok=ok, action=action, message=message, state=self.get_state(), detail=detail)

    # ------------------------------------------------------------ 행동
    def move_to(self, x, y, z, yaw_deg):
        target = np.array([x, y, z])
        h = math.radians(yaw_deg) / 2
        qx, qy, qz, qw = math.cos(h), math.sin(h), 0.0, 0.0  # 그리퍼가 아래를 향하고 yaw만큼 돈 자세 (Isaac Sim과 같다)
        hand = target - quat_to_matrix(qx, qy, qz, qw)[:, 2] * franka.TCP_OFFSET_M  # 손가락 끝 → 손 원점
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in hand)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
        req = GetCartesianPath.Request()
        req.header.frame_id = "panda_link0"
        req.start_state.is_diff = True  # 지금 상태에서 출발
        req.group_name, req.link_name = "panda_arm", "panda_hand"
        req.waypoints = [pose]
        req.max_step = 0.005  # 5mm 간격으로 IK를 풀며 직선을 따라간다
        req.avoid_collisions = True
        t0 = time.perf_counter()
        res = self._wait(self.cartesian.call_async(req), "compute_cartesian_path")
        plan_s = time.perf_counter() - t0
        if res.fraction < 0.999:
            return self._result(False, "move_to", f"직선 경로를 {res.fraction * 100:.0f}%까지만 만들 수 있어 움직이지 않았습니다",
                                plan_s=round(plan_s, 4), path_fraction=round(res.fraction, 3))
        pts = res.solution.joint_trajectory.points
        duration = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9 if pts else 0.0
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = res.solution
        out = self._action(self.execute, goal, "execute_trajectory")
        time.sleep(0.2)  # 마지막 joint_states와 TF가 들어올 시간
        err = float(np.linalg.norm(self.tcp_pose()[0] - target))
        code = out.error_code.val if out is not None else None
        ok = code == 1 and err < ARRIVE_TOL_M  # MoveItErrorCodes.SUCCESS = 1
        msg = "도착" if ok else f"목표에서 {err * 100:.1f}cm 떨어진 곳에서 멈췄습니다 (MoveIt 결과 코드 {code})"
        return self._result(ok, "move_to", msg, position_error_m=round(err, 4), plan_s=round(plan_s, 4),
                            trajectory_s=round(duration, 3), path_points=len(pts))

    def _fingers(self, each_m, effort=70.0):
        goal = GripperCommand.Goal()
        goal.command.position, goal.command.max_effort = float(each_m), float(effort)
        out = self._action(self.gripper, goal, "gripper_cmd")
        time.sleep(0.2)
        return out

    def grasp(self):
        self._fingers(0.0)
        width = self.gripper_width()
        if width < franka.GRASP_MIN_WIDTH_M:
            return self._result(False, "grasp", "손가락 사이에 잡힌 물체가 없습니다", width_m=round(width, 4))
        return self._result(True, "grasp", f"물체를 잡았습니다 (손가락 간격 {width * 100:.1f}cm)", width_m=round(width, 4))

    def release(self):
        self._fingers(franka.GRIPPER_MAX_WIDTH_M / 2)
        return self._result(True, "release", "그리퍼를 열었습니다", width_m=round(self.gripper_width(), 4))

    def move_joints(self, q):
        q = [float(v) for v in q[:7]]
        now = [self.joints.get(j, 0.0) for j in ARM_JOINTS]
        duration = max(1.0, max(abs(a - b) for a, b in zip(q, now)) / HOME_SPEED_RAD_S)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        pt = JointTrajectoryPoint(positions=q, velocities=[0.0] * 7)
        pt.time_from_start = Duration(seconds=duration).to_msg()
        goal.trajectory.points = [pt]
        out = self._action(self.arm, goal, "follow_joint_trajectory")
        time.sleep(0.2)
        err = max(abs(self.joints.get(j, 0.0) - v) for j, v in zip(ARM_JOINTS, q))
        ok = out is not None and out.error_code == 0 and err < 0.02
        return self._result(ok, "move_joints", "도착" if ok else f"관절이 목표에서 최대 {err:.3f} rad 떨어져 있습니다",
                            joint_error_rad=round(err, 4), trajectory_s=round(duration, 3))

    def home(self):
        self._fingers(franka.GRIPPER_MAX_WIDTH_M / 2)
        r = self.move_joints(franka.READY_JOINTS[:7])
        return self._result(r.ok, "home", "준비 자세" if r.ok else r.message, **r.detail)

    def reset(self, seed=0, scene=None):
        """시뮬레이터가 아니므로 장면을 되돌릴 수 없다. 팔만 준비 자세로 보낸다."""
        r = self.home()
        return self._result(r.ok, "reset", "장면 초기화 없음 (팔만 준비 자세로)")
