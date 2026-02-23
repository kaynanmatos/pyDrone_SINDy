import numpy as np
from numpy import pi

def traj_line(t):
    initial_pos = np.array([0.0, 1.0])
    v_max = 2.0
    a_max = 2.0

    if(t <= v_max/a_max):
        dt = t
        acc = np.array([a_max,0.0])
        vel = acc*dt
        pos = 0.5*acc*dt**2
    elif(t <= 2*v_max/a_max):
        dt = t - v_max/a_max
        acc = np.array([0, 0])
        vel = np.array([v_max, 0])
        pos = np.array([v_max**2/(2*a_max),0]) + np.array([v_max*dt, 0])
    elif(t <= 3*v_max/a_max):
        dt = t - 2*v_max/a_max
        acc = np.array([-a_max, 0])
        vel = np.array([v_max, 0]) + acc*dt
        pos = (np.array([3*v_max**2/(2*a_max), 0]) + np.array([v_max,0])*dt + 0.5*acc*dt**2)
    else:
        acc= np.array([0,0])
        vel = np.array([0,0])
        pos = np.array([2*v_max**2/a_max, 0])

    desired_state = np.hstack((initial_pos + pos, vel, acc))

    return desired_state

def traj_diamond(t):
    v_max = 0.5
    a_max = 1.0

    initial_pos1 = np.array([0.0, 1.8])

    R45 = np.array([[np.cos(np.pi/4), -np.sin(np.pi/4)],
                    [np.sin(np.pi/4),  np.cos(np.pi/4)]])
    Rm45 = np.array([[np.cos(-np.pi/4), -np.sin(-np.pi/4)],
                     [np.sin(-np.pi/4),  np.cos(-np.pi/4)]])
    Rm135 = np.array([[np.cos(-3*np.pi/4), -np.sin(-3*np.pi/4)],
                      [np.sin(-3*np.pi/4),  np.cos(-3*np.pi/4)]])

    step_vec = np.array([2 * v_max**2 / a_max, 0.0])

    initial_pos2 = initial_pos1 + R45 @ step_vec
    initial_pos3 = initial_pos2 + Rm45 @ step_vec
    initial_pos4 = initial_pos3 + Rm135 @ step_vec

    t_seg = 4 * v_max / a_max

    if t >= 4 * t_seg:
        t = 4 * t_seg
        t_prune = t_seg
    else:
        t_prune = np.mod(max(0.0, t - 1e-5), t_seg)

    if t <= t_seg:
        initial_pos = initial_pos1
    elif t <= 2 * t_seg:
        initial_pos = initial_pos2
    elif t <= 3 * t_seg:
        initial_pos = initial_pos3
    else:
        initial_pos = initial_pos4

    theta = np.pi/4 - np.floor(max(0.0, t - 1e-5) / t_seg) * np.pi/2

    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])

    if t_prune <= v_max / a_max:
        dt = t_prune
        acc = np.array([a_max, 0.0])
        vel = acc * dt
        pos = 0.5 * acc * dt**2

    elif t_prune <= 2 * v_max / a_max:
        dt = t_prune - v_max / a_max
        acc = np.array([0.0, 0.0])
        vel = np.array([v_max, 0.0])
        pos = np.array([v_max**2 / (2*a_max), 0.0]) + np.array([v_max * dt, 0.0])

    elif t_prune <= 3 * v_max / a_max:
        dt = t_prune - 2 * v_max / a_max
        acc = np.array([-a_max, 0.0])
        vel = np.array([v_max, 0.0]) + acc * dt
        pos = (np.array([3*v_max**2 / (2*a_max), 0.0]) +
               np.array([v_max, 0.0]) * dt +
               0.5 * acc * dt**2)

    else:
        acc = np.array([0.0, 0.0])
        vel = np.array([0.0, 0.0])
        pos = np.array([2*v_max**2 / a_max, 0.0])

    pos = initial_pos + R @ pos
    vel = R @ vel
    acc = R @ acc

    desired_state = np.concatenate([pos, vel, acc])

    return desired_state