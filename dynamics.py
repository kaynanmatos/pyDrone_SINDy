import numpy as np
from numpy import pi
from get_quad_params import mass, gravity, Ixx, arm_length, min_force, max_force
from trajectory import traj_line, traj_diamond
from controller import controller
from planar_quad_eom import planar_quad_eom

T_TOTAL = 10             
T_STEP = 0.01
T_OUT = np.arange(0, T_TOTAL, T_STEP)    
u1 = np.zeros(1000)
u2 = np.zeros(1000)
des_state = np.zeros((6,1000))
states = np.zeros((6,1000))
states_out = np.zeros((6,1000))


def simulate_dynamics(traj_type):
    i = 0
    index = 0
    if(traj_type == "line"):
        for index, t in enumerate(T_OUT):
            des_state[:, index] = traj_line(t)
    elif(traj_type == "diamond"):
        for index, t in enumerate(T_OUT):
            des_state[:, index] = traj_diamond(t)

    states[:,0] = [des_state[0,0], des_state[1,0], 0, des_state[2,0], des_state[3,0], 0]
    
    for i in range (1, 1000):
        
        states_out[:, i] = states[:, i-1]
        
        u1[i], u2[i] = controller(states[:, i-1], des_state[:, i])

        ui = np.array([u1[i], u2[i]])

        f = lambda time, states, u=ui: planar_quad_eom(
            t,
            states,
            u
        )

        x = states[:, i-1]   # current state (6,)

        k1 = f(T_OUT[i], x)
        k2 = f(T_OUT[i] + T_STEP/2, x + k1*T_STEP/2)
        k3 = f(T_OUT[i] + T_STEP/2, x + k2*T_STEP/2)
        k4 = f(T_OUT[i] + T_STEP, x + k3*T_STEP)

        k = (1/6)*(k1 + 2*k2 + 2*k3 + k4)

        states[:, i] = x + k*T_STEP

    return T_OUT, states_out, [u1, u2], des_state



