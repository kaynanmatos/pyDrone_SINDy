import numpy as np
from numpy import pi
from dynamics import simulate_dynamics
import trajectory
import controller
import matplotlib.pyplot as plt
from handleData import write_simulation_to_csv
import pandas as pd


traj_type = "diamond"

t_out, state_out, ctrl, ref_traj = simulate_dynamics(traj_type)

write_simulation_to_csv("./DATA.csv", t_out, state_out, ctrl, ref_traj)

