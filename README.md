# 6-DOF Arm Teleoperation with Inverse Kinematics

Keyboard teleoperation of a Universal Robots UR5e in [MuJoCo](https://mujoco.org/), built on forward kinematics, a geometric Jacobian and an inverse kinematics solver written from scratch in NumPy.

You move a target pose with the keyboard, and the solver finds the joint angles that bring the end effector to it.

<p align="center">
  <img src="docs/demo.gif" width="480" alt="Keyboard teleoperation of the UR5e in MuJoCo">
</p>

## Features

- Forward kinematics from Denavit–Hartenberg parameters
- 6×6 geometric Jacobian
- Iterative IK for full position and orientation targets, with damping to handle singularities
- Real-time teleoperation in the MuJoCo viewer
- Forward kinematics and Jacobian tested against MuJoCo

The simulation is purely kinematic: joint positions are set directly, without dynamics, motor control or collision avoidance.

## Installation

Developed with Python 3.12 on Linux (X11).

```bash
git clone https://github.com/balamutnypapcio/6dof-arm-teleop-ik.git
cd 6dof-arm-teleop-ik
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Teleoperation

Run from the repository root:

```bash
python -m mujoco_teleop.teleop
```

Hold a key to move the target. Hold Shift as well to rotate it instead. All axes are those of the robot base frame.

| Key | Move | With Shift |
|---|---|---|
| Up / Down | +x / −x | rotate about +x / −x |
| Left / Right | +y / −y | rotate about +y / −y |
| Page Up / Page Down | +z / −z | rotate about +z / −z |
| Home | return to the start pose | same |

In the viewer, the red sphere marks the target position and the blue line shows the direction of its z axis. If the target moves out of reach, it returns to the last pose the arm was able to reach.

Home moves the joints straight back to the start configuration, without using the IK solver. Press any movement key to stop on the way.

Speeds and limits are constants at the top of [`teleop.py`](mujoco_teleop/teleop.py).

> **Note:** Keys are read system-wide with `pynput`, so the arm also responds while another window has focus. On Wayland, `pynput` may not receive all key presses.

## Using the solver

```python
import numpy as np
from arm_kinematics.dh import forward_kinematics
from arm_kinematics.ik import newton_raphson_ik

q_goal = np.array([0.3, -1.2, 1.5, -0.8, 1.1, 0.4])
T_target = forward_kinematics(q_goal)[-1]  # 4x4 pose of the end effector

q, converged = newton_raphson_ik(T_target, q0=q_goal + 0.1)
```

Always check `converged`: it is `False` if the solver did not reach the target within `max_iter` iterations. A pose usually has several joint solutions, and the one you get depends on the initial guess `q0`.

## How it works

**Forward kinematics.** Each joint contributes one DH transform. Multiplying them gives the pose of every frame, from the base to the end effector.

**Jacobian.** For revolute joint *i* with axis *zᵢ* and origin *pᵢ*, and end-effector position *pₑ*, the column is

$$J_i = \begin{bmatrix} z_i \times (p_e - p_i) \\ z_i \end{bmatrix}$$

**Inverse kinematics.** Each iteration computes the pose error $e$ (position difference and rotation vector) and takes a damped least-squares step:

$$\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e$$

With $\lambda = 0$ this is the plain Newton–Raphson step, which fails when the Jacobian is singular. The damping term keeps the system solvable. The default is $\lambda = 0.01$, and iteration stops when $\lVert e \rVert < 10^{-4}$ (metres and radians combined).

Damping alone does not rule out large steps, so the teleoperation loop also limits each joint to 0.1 rad per frame.

## Tests

```bash
python -m pytest
```

Use `python -m pytest` rather than plain `pytest`, so that the packages are found from the repository root.

The tests compare forward kinematics and the Jacobian with MuJoCo at random configurations. For IK, they check that solutions reach the target pose, that unreachable targets are reported, and that a singular starting configuration is handled.

## Project structure

```
arm_kinematics/
  dh.py           DH parameters and forward kinematics
  jacobian.py     geometric Jacobian
  ik.py           inverse kinematics solver
mujoco_teleop/
  teleop.py       keyboard teleoperation
models/
  universal_robots_ur5e/   MuJoCo model of the UR5e
tests/
```

## License

The code is released under the [Apache License 2.0](LICENSE). The UR5e model in `models/universal_robots_ur5e` has its own [BSD-3-Clause license](models/universal_robots_ur5e/LICENSE).
