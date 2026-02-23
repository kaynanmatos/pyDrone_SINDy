import numpy as np
from numpy import pi
from get_quad_params import mass, gravity, Ixx, arm_length, min_force, max_force

def controller(states, des_state):
    Kvz = 15
    Kpz = 50

    Kvphi = 20
    Kpphi = 80

    Kvy = 15
    Kpy = 60

    y = states[0]
    y_dot = states[3]

    z = states[1]
    z_dot = states[4]

    phi = states[2]
    phi_dot = states[5]
    
    y_des = des_state[0]
    y_dot_des = des_state[2]
    y_ddot_des = des_state[4]

    z_des = des_state[1]
    z_dot_des = des_state[3]
    z_ddot_des = des_state[5]

    phi_c = -(y_ddot_des + Kvy*(y_dot_des - y_dot) + Kpy*(y_des - y))/gravity
    phi_c_dot = -(Kvy*(y_ddot_des + gravity*phi) + Kpy*(y_dot_des - y_dot))/gravity
    
    U1 = mass*(gravity + z_ddot_des + Kvz*(z_dot_des - z_dot) + Kpz*(z_des - z))
    U2 = Ixx*( Kvphi*(phi_c_dot - phi_dot) + Kpphi*(phi_c - phi))
    
    return U1,U2

