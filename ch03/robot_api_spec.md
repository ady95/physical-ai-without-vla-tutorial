# Robot API reference (Franka Panda in Isaac Sim)

This document is given to the coding agent as-is (book chapter 03-3, 03-4).

## Coordinate frame and units
- Robot base frame, meters. x: forward from the robot, y: robot's left, z: up. Origin at the base center on the floor.
- All positions refer to the TCP (tool center point): the midpoint between the two fingertips.
- The gripper always points straight down. `yaw_deg` rotates the gripper about the vertical axis
  (0 = fingers close along the y axis; positive = counter-clockwise seen from above). Range -180..180.

## Workspace limits (calls outside are rejected before execution, nothing moves)
- x 0.25..0.75, y -0.55..0.55, z 0.015..0.60. Values larger than 3.0 are rejected as a likely mm/m mix-up.

## Methods of `robot`
Every action returns a dict: `{"ok": bool, "action": str, "message": str, "state": <state dict>, "detail": dict,
"args": dict, "rejected": bool, "elapsed_s": float}`. `rejected` is True when validation refused the call.

- `robot.get_state() -> dict`
  - `tcp_position_m`: [x, y, z], `tcp_yaw_deg`: float, `gripper_width_m`: float (0.08 = fully open)
  - `holding`: bool (fingers closed on an object), `joint_positions_rad`: 9 values (7 arm joints + 2 fingers)
  - `objects`: {name: [x, y, z]} object center positions, `objects_yaw_deg`: {name: yaw}, `sim_time_s`: float
- `robot.move_to(x, y, z, yaw_deg=0.0) -> dict`
  - Moves the TCP along a straight line in task space to the target, gripper pointing down.
  - `ok` is False if no path was found or the TCP stopped more than 1 cm from the target
    (`detail["position_error_m"]` tells how far).
- `robot.grasp() -> dict` closes the fingers. `ok` is True only if an object is held afterwards.
- `robot.release() -> dict` opens the fingers fully.
- `robot.home() -> dict` returns to the ready pose (joint-space motion).

## Scene
- Three cubes `red_block`, `green_block`, `yellow_block`, edge 0.05 m, resting on the floor (center z = 0.025).
  Their x, y and yaw change every episode: x 0.38..0.62, y -0.42..-0.08, yaw -45..45 degrees, at least 0.10 m apart.
  Read them from `get_state()`; do not hard-code them. A cube looks the same every 90 degrees of yaw.
- A static blue tray, 0.20 x 0.20 x 0.01 m, centered at (0.55, 0.20); its top surface is at z = 0.01.
- Target cells on the tray (x, y): red_block (0.51, 0.16), green_block (0.59, 0.16), yellow_block (0.55, 0.24).
- The fingers open to 0.08 m; a cube is 0.05 m wide.

## Python modules you may import
- `math`, `numpy`
- `robots.kinematics` (the robot's own kinematics, numpy based; does not move the robot)
  - `down_pose(x, y, z, yaw_deg) -> 4x4 ndarray`: TCP pose with the gripper pointing down
  - `ik(T, q_seed, frame="tcp") -> (q, ok, iters)`: damped least-squares IK for the 7 arm joints
  - `fk(q, frame="tcp") -> 4x4 ndarray`, `Q_MIN`, `Q_MAX`: joint limits (7 values, rad)
- `robots.franka`: `READY_JOINTS` (9 values, ready pose), `TCP_OFFSET_M`, `GRIPPER_MAX_WIDTH_M`

## Execution rules
- Define `run_episode(robot)`; it runs one episode. The scene has already been reset when it is called.
- No file, network, process or dynamic-code access. Names starting with `_` are off limits.
- At most 200 robot calls per episode. `print` output is collected and shown back to you.
- The robot runs in a physics simulator: actions can fail. Check return values.
