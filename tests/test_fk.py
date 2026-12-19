from pathlib import Path

import mujoco
import numpy as np
import pytest

from arm_kinematics.dh import forward_kinematics

MODEL_PATH = Path(__file__).parents[1] / "models/universal_robots_ur5e/ur5e.xml"

def test_fk_returns_base_plus_six_frames():
    frames = forward_kinematics(np.zeros(6))
    assert len(frames) == 7
    np.testing.assert_allclose(frames[0], np.eye(4))

def test_fk_matches_mujoco():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)

    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        site = data.site("attachment_site")

        T = forward_kinematics(q)[-1]
        np.testing.assert_allclose(T[:3, 3], site.xpos, atol=1e-6)
        np.testing.assert_allclose(T[:3, :3], site.xmat.reshape(3, 3), atol=1e-6)