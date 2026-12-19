import numpy as np

from arm_kinematics.dh import forward_kinematics

def geometrical_jackobian(q):
    Ts = forward_kinematics(q)
    p_e = Ts[6][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        p_i = Ts[i][:3, 3]
        z_i = Ts[i][:3, 2]
        J[:3, i] = np.cross(z_i, p_e - p_i)
        J[3:, i] = z_i
    return J
