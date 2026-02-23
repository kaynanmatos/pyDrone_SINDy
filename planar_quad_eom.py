import numpy as np
from get_quad_params import mass, gravity, Ixx, arm_length, min_force, max_force

def planar_quad_eom(time, states, control_action):

    y, z, phi, y_dot, z_dot, phi_dot = states

    u1, u2 = control_action

    f1 = 0.5 * (u1 - u2 / arm_length)
    f2 = 0.5 * (u1 + u2 / arm_length)

    f1_saturated = np.clip(f1, min_force/2, max_force/2)
    f2_saturated = np.clip(f2, min_force/2, max_force/2)

    saturated_u1 = f1_saturated + f2_saturated
    saturated_u2 = (f2_saturated - f1_saturated) * arm_length

    dstates = np.array([
        y_dot,
        z_dot,
        phi_dot,
        -saturated_u1 * np.sin(phi) / mass,
        saturated_u1 * np.cos(phi) / mass - gravity,
        saturated_u2 / Ixx
    ])

    return dstates

