import numpy as np
import pysindy as ps
from scipy.integrate import odeint
from scipy.integrate import solve_ivp
from handleData import viz_result, load_data, organize_data


def get_states_and_controls(df):
    t, y, z, phi, v, w, phi_dot, u1, u2, y_ref, z_ref = organize_data(df)
    X = np.stack((y, z, phi, v, w, phi_dot), axis=-1)
    U = np.stack((u1, u2), axis=-1)
    return t, X, U

# def get_states_and_controls(df):
#     t, x, y, z, dx, dy, dz, ddx, ddy, ddz, theta, phi, psi, dtheta, dphi, dpsi,  ddtheta, ddphi, ddpsi, u1, u2, u3, u4 = organize_data(df)
#     X = np.stack((x, y, z, theta, phi, psi, dx, dy, dz, dtheta, dphi, dpsi), axis=-1)
#     dataX = np.stack((y, z, phi, dy, dz, dphi), axis = -1)
#     ddX = np.stack((ddx, ddy, ddz, ddtheta, ddphi, ddpsi), axis=-1)
#     U = np.stack((u1, u2), axis=-1)
#     return t, dataX, U


file_dir = './DATA.csv'
# file_dir = '../6dof_uav/DATA.csv'
# file_dir = '../Data_Driven_Quadrotor_Dynamics/DATA/all_out.csv'

df = load_data(file_dir)

t, X, U = get_states_and_controls(df)

print(X.shape)

t = t.to_numpy()
dt = t[1] - t[0]

differentiation_method = ps.FiniteDifference(order=1)
poly_library = ps.PolynomialLibrary(degree=1)
fourier_library = ps.FourierLibrary()

n_inputs = 8
n_libs = 2
inputs_temp = np.tile(np.arange(0, n_inputs, 1), n_libs)
inputs_per_library = np.reshape(inputs_temp, (n_libs, n_inputs))

inputs_per_library[0, 2] = 1
inputs_per_library[1, 0] = 2
inputs_per_library[1, 1] = 2
inputs_per_library[1, 2] = 2
inputs_per_library[1, 3] = 2
inputs_per_library[1, 4] = 2
inputs_per_library[1, 5] = 2
inputs_per_library[1, 6] = 2
inputs_per_library[1, 7] = 2

tensor_array = [[1, 1]]

generalized_library = ps.GeneralizedLibrary(
    [poly_library, fourier_library],
    tensor_array=tensor_array,
    inputs_per_library=inputs_per_library,
)

optimizer = ps.SR3(threshold=0.45, thresholder="l1", max_iter=1000, tol=1e-1)
feature_names = ["y", "z", "phi", "y'", "z'", "phi'", "u1", "u2"]

model = ps.SINDy(differentiation_method=differentiation_method,
                 feature_library=generalized_library,
                 optimizer=optimizer,
                 feature_names=feature_names)

model.fit(X, u=U, t=dt, ensemble=True)

model.print()

# print(model.get_feature_names())


x_dot_test_predicted = model.predict(X, u=U)
x_dot_test_computed = model.differentiate(X, t=dt)

feature_name = ["y", "z", r"$\phi$"]

viz_result(t, x_dot_test_computed, x_dot_test_predicted, feature_name)
