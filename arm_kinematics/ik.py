import numpy as np
from scipy.spatial.transform import Rotation

from arm_kinematics.dh import forward_kinematics
from arm_kinematics.jackobian import geometrical_jackobian

def newton_raphson_ik(T_target: np.ndarray, q0: np.ndarray, max_iter: int = 100) -> tuple[np.ndarray, bool]:
    q = q0.astype(float).copy()

    for _ in range(max_iter):
        T = forward_kinematics(q)[-1]
        e_p = T_target[:3, 3] - T[:3, 3]
        R_err = T_target[:3, :3] @ np.transpose(T[:3, :3])
        e_w = Rotation.from_matrix(R_err).as_rotvec()
        e = np.concatenate([e_p, 0.5*e_w])

        if np.linalg.norm(e) < 1e-4:
            return q, True
        
        J = geometrical_jackobian(q)
        dq = np.linalg.solve(J, e)
        q = q + dq

    return q, False
