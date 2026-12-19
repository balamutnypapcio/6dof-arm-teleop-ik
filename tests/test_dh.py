import numpy as np
import pytest

from arm_kinematics.dh import dh_transform

def test_zero_params_give_identity():
    T = dh_transform(a=0, alpha=0, d=0, theta=0)
    np.testing.assert_allclose(T, np.eye(4), atol=1e-12)

def test_known_tranfostm():
    T = dh_transform(a=1, alpha=np.pi/2, d=2, theta=0)
    expected = np.array([
        [1, 0,  0, 1],
        [0, 0, -1, 0],
        [0, 1,  0 ,2],
        [0, 0,  0, 1],
    ])
    np.testing.assert_allclose(T, expected, atol=1e-12)
