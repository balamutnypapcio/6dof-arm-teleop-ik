import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from pynput import keyboard
from scipy.spatial.transform import Rotation

from arm_kinematics.dh import forward_kinematics
from arm_kinematics.ik import newton_raphson_ik

MODEL_PATH = Path(__file__).parents[1] / "models/universal_robots_ur5e/scene.xml"

ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

Q_START = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

LIN_SPEED = 0.10               # m/s while a key is held
ANG_SPEED = np.radians(45.0)   # rad/s while a key is held
MAX_JOINT_STEP = 0.1           # rad per frame, protects against IK jumps near singularities
IK_ITERS_PER_FRAME = 5
REACH_TOL = 0.005              # m, if IK misses the target by more, the move is rejected

AXIS_KEYS = {
    keyboard.Key.up: (0, +1),         # forward  (+x)
    keyboard.Key.down: (0, -1),       # backward (-x)
    keyboard.Key.left: (1, +1),       # left     (+y)
    keyboard.Key.right: (1, -1),      # right    (-y)
    keyboard.Key.page_up: (2, +1),    # up       (+z)
    keyboard.Key.page_down: (2, -1),  # down     (-z)
}
SHIFT_KEYS = {keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r}


class Teleop:
    def __init__(self, T_start: np.ndarray) -> None:
        self.lock = threading.Lock()
        self.T_target = T_start.copy()
        self.held: set = set()
        self.shift = False
        self.homing = False

    def on_press(self, key) -> None:
        with self.lock:
            if key in SHIFT_KEYS:
                self.shift = True
            elif key == keyboard.Key.home:
                self.homing = True
            elif key in AXIS_KEYS:
                self.homing = False
                self.held.add(key)

    def on_release(self, key) -> None:
        with self.lock:
            if key in SHIFT_KEYS:
                self.shift = False
            self.held.discard(key)

    def update(self, dt: float) -> None:
        with self.lock:
            if self.homing:
                return
            directions = np.zeros(3)
            for key in self.held:
                axis, sign = AXIS_KEYS[key]
                directions[axis] += sign
            if not directions.any():
                return
            if self.shift:
                dR = Rotation.from_rotvec(directions * ANG_SPEED * dt).as_matrix()
                self.T_target[:3, :3] = dR @ self.T_target[:3, :3]
            else:
                self.T_target[:3, 3] += directions * LIN_SPEED * dt

    def get(self) -> np.ndarray:
        with self.lock:
            return self.T_target.copy()

    def set(self, T: np.ndarray) -> None:
        with self.lock:
            self.T_target = T.copy()

    def is_homing(self) -> bool:
        with self.lock:
            return self.homing

    def stop_homing(self) -> None:
        with self.lock:
            self.homing = False



def draw_target(viewer, T: np.ndarray) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0
    mujoco.mjv_initGeom(
        scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.02, 0.0, 0.0],
        pos=T[:3, 3],
        mat=np.eye(3).flatten(),
        rgba=np.array([1.0, 0.2, 0.2, 0.5], dtype=np.float32),
    )
    mujoco.mjv_connector(
        scn.geoms[1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        0.005,
        T[:3, 3],
        T[:3, 3] + 0.08 * T[:3, 2],
    )
    scn.geoms[1].rgba = np.array([0.2, 0.4, 1.0, 0.8], dtype=np.float32)
    scn.ngeom = 2



def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    qpos_ids = [model.joint(name).qposadr[0] for name in ARM_JOINTS]

    q = Q_START.copy()
    teleop = Teleop(forward_kinematics(q)[-1])
    T_last_ok = teleop.get()

    listener = keyboard.Listener(on_press=teleop.on_press, on_release=teleop.on_release)
    listener.start()

    last_time = time.time()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            frame_start = time.time()
            dt = frame_start - last_time
            last_time = frame_start

            teleop.update(dt)

            if teleop.is_homing():
                # joint-space motion, IK may not converge from far away
                q = q + np.clip(Q_START - q, -MAX_JOINT_STEP, MAX_JOINT_STEP)
                T_last_ok = forward_kinematics(q)[-1]
                teleop.set(T_last_ok)
                if np.allclose(q, Q_START):
                    teleop.stop_homing()
            else:
                T_target = teleop.get()
                q_ik, ok = newton_raphson_ik(T_target, q, max_iter=IK_ITERS_PER_FRAME)
                dq = np.zeros(6)
                if ok and np.all(np.isfinite(q_ik)):
                    dq = np.clip(q_ik - q, -MAX_JOINT_STEP, MAX_JOINT_STEP)
                    q = q + dq

                T_now = forward_kinematics(q)[-1]
                miss = np.linalg.norm(T_now[:3, 3] - T_target[:3, 3])
                if miss < REACH_TOL:
                    T_last_ok = T_target
                elif np.max(np.abs(dq)) < 1e-4:
                    teleop.set(T_last_ok)

            data.qpos[qpos_ids] = q
            mujoco.mj_forward(model, data)
            draw_target(viewer, teleop.get())
            viewer.sync()

            time.sleep(max(0.0, 1/60 - (time.time() - frame_start)))

    listener.stop()


if __name__ == "__main__":
    main()