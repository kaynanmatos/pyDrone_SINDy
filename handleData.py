import csv
import numpy as np
from dynamics import simulate_dynamics
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams.update(mpl.rcParamsDefault)
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
import math
import scienceplots

plt.style.use(['science'])
plt.rcParams['text.usetex'] = False

def write_simulation_to_csv(filename, time, states, controls, des_state):
    u1, u2 = controls
    N = len(time)

    header = ["t", "y", "z", "phi", "dy", "dz", "phi_dot", "u1", "u2", "y_ref", "z_ref"]
    
    with open(filename, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for i in range(1, N):
            row = [time[i], 
                   states[0, i], states[1, i], states[2, i], states[3, i], states[4, i], states[5, i], 
                   u1[i], u2[i], 
                   des_state[0,i], des_state[1,i]] 
            writer.writerow(row)

def load_data(file_dir):
    print('loading data..')
    df = pd.read_csv(file_dir)  #loading pre-data
    print('data loaded')
    return df

def organize_data(df):
    t = df[df.columns[0]]
    y = df[df.columns[1]]
    z = df[df.columns[2]]
    phi = df[df.columns[3]]
    v = df[df.columns[4]]
    w = df[df.columns[5]]
    phi_dot = df[df.columns[6]]
    u1 = df[df.columns[7]]
    u2 = df[df.columns[8]]
    y_ref = df[df.columns[9]]
    z_ref = df[df.columns[10]]
    return t, y, z, phi, v, w, phi_dot, u1, u2, y_ref, z_ref

# def organize_data(df):
#     t = df[df.columns[0]]
#     x = df[df.columns[1]]
#     y = df[df.columns[2]]
#     z = df[df.columns[3]]
#     dx = df[df.columns[4]]
#     dy = df[df.columns[5]]
#     dz = df[df.columns[6]]
#     ddx = df[df.columns[7]]
#     ddy = df[df.columns[8]]
#     ddz = df[df.columns[9]]
#     theta = df[df.columns[10]]
#     phi = df[df.columns[11]]
#     psi = df[df.columns[12]]
#     dtheta = df[df.columns[13]]
#     dphi = df[df.columns[14]]
#     dpsi = df[df.columns[15]]
#     ddtheta = df[df.columns[16]]
#     ddphi = df[df.columns[17]]
#     ddpsi = df[df.columns[18]]
#     u1 = df[df.columns[19]]
#     u2 = df[df.columns[20]]
#     u3 = df[df.columns[21]]
#     u4 = df[df.columns[22]]

#     return t, x, y, z, dx, dy, dz, ddx, ddy, ddz, theta, phi, psi, dtheta, dphi, dpsi,  ddtheta, ddphi, ddpsi, u1, u2, u3, u4


def viz_result(t, x_dot_test_computed, x_dot_test_predicted, feature_name):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(t,
                x_dot_test_computed[:, 0],
                color='firebrick',
                linewidth=3,
                label=feature_name[0] + ' numerical derivative')
    plt.plot(t,
                x_dot_test_predicted[:, 0],
                color='silver',
                lw=2,
                linestyle='--',
                label=feature_name[0] + ' model predicted derivative')
    plt.grid(True)
    plt.xlabel(r"$t$", fontsize=24)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.legend(loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=12,
        frameon=False)


    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(t,
                x_dot_test_computed[:, 1],
                color='firebrick',
                linewidth=3,
                label=feature_name[1] + ' numerical derivative')
    plt.plot(t,
                x_dot_test_predicted[:, 1],
                color='silver',
                lw=2,
                linestyle='--',
                label=feature_name[1] + ' model predicted derivative')
    plt.grid(True)
    plt.xlabel(r"$t$", fontsize=24)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.legend(loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=12,
        frameon=False)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(t,
                x_dot_test_computed[:, 2],
                color='firebrick',
                linewidth=3,
                label=feature_name[2] + ' numerical derivative')
    plt.plot(t,
                x_dot_test_predicted[:, 2],
                color='silver',
                lw=2,
                linestyle='--',
                label=feature_name[2] + ' model predicted derivative')
    plt.grid(True)
    plt.xlabel(r"$t$", fontsize=24)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.legend(loc='upper left',
        bbox_to_anchor=(1.02, 1),
        fontsize=12,
        frameon=False)

    plt.show()




