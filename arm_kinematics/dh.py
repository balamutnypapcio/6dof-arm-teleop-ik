import numpy as np

DH_PARAMS = np.array([
    [ 0.0,    np.pi/2,  0.163,  np.pi],   # π = rotation of base in MuJoCo
    [-0.425,  0.0,      0.0,    0.0  ],
    [-0.392,  0.0,      0.0,    0.0  ],
    [ 0.0,    np.pi/2,  0.134,  0.0  ],
    [ 0.0,   -np.pi/2,  0.1,    0.0  ],
    [ 0.0,    0.0,      0.1,    0.0  ],
])

def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,   sa,     ct,    d   ],
        [0,   0,      0,     1   ], 
    ])

def forward_kinematics(q):
    T = np.eye(4)
    frames = [T]
    for (a, alpha, d), theta in zip(DH_PARAMS, q):
        T = T @ dh_transform(a, alpha, d, theta)
        frames.append(T)
    return frames