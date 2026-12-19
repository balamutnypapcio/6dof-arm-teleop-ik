import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm_kinematics.dh import forward_kinematics
from arm_kinematics.ik import newton_raphson_ik

Q_REF = np.array([0.3, -1.2, 1.5, -0.8, 1.1, 0.4])


def pose_error(T_target, q):
    T = forward_kinematics(q)[-1]
    pos = np.linalg.norm(T_target[:3, 3] - T[:3, 3])
    rot = Rotation.from_matrix(T_target[:3, :3] @ T[:3, :3].T).magnitude()
    return pos, rot


def test_start_at_solution_returns_immediately():
    T = forward_kinematics(Q_REF)[-1]
    q, ok = newton_raphson_ik(T, Q_REF, max_iter=1)
    assert ok
    np.testing.assert_allclose(q, Q_REF)


def test_round_trip_reaches_target_pose():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q_true = Q_REF + rng.uniform(-0.3, 0.3, 6)
        q0 = q_true + rng.uniform(-0.1, 0.1, 6)
        T = forward_kinematics(q_true)[-1]

        q, ok = newton_raphson_ik(T, q0)

        assert ok
        pos, rot = pose_error(T, q)
        assert pos < 1e-3
        assert rot < 1e-3


def test_unreachable_target_reports_failure():
    T = forward_kinematics(Q_REF)[-1].copy()
    T[:3, 3] = [5.0, 0.0, 0.0]
    _, ok = newton_raphson_ik(T, Q_REF)
    assert not ok


def test_does_not_modify_q0():
    T = forward_kinematics(Q_REF)[-1]
    q0 = Q_REF + 0.1
    before = q0.copy()
    newton_raphson_ik(T, q0)
    np.testing.assert_array_equal(q0, before)


def test_converges_quickly_near_solution():
    T = forward_kinematics(Q_REF)[-1]
    _, ok = newton_raphson_ik(T, Q_REF + 0.1, max_iter=6)
    assert ok


def test_singular_start_does_not_crash():
    T = forward_kinematics(Q_REF)[-1]
    q, ok = newton_raphson_ik(T, np.zeros(6))
    assert ok