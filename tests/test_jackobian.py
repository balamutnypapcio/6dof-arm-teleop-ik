from pathlib import Path

import mujoco
import numpy as np
import pytest

from arm_kinematics.jackobian import geometrical_jackobian

MODEL_PATH = Path(__file__).parents[1] / "models/universal_robots_ur5e/ur5e.xml"

def test_jackobian_matches_mujoco():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    site_id = model.site("attachment_site").id

    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

        J = geometrical_jackobian(q)
        np.testing.assert_allclose(J[:3], jacp, atol=1e-6)
        np.testing.assert_allclose(J[3:], jacr, atol=1e-6)
        