"""
Demo EKF skeleton.

M.P. Hayes UCECE

See ekf.py and section 11.4.1 in ENMT482 course reader for details
"""
import numpy as np
from numpy import sqrt, arctan2, zeros, array, loadtxt, cos, sin, loadtxt, diag
from scipy.optimize import curve_fit

from ekf import EKF

t, x, y, z1, z2 = loadtxt('partA\\training.csv', skiprows=1, delimiter=',').T

# Beacon positions
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0


r, z = loadtxt('partA/ankh.csv', skiprows=1, delimiter=',').T

def model(r, a, b):
    return (a + b * r) * (r >= 50.0)

params, cov = curve_fit(model, r, z, p0=[-5, 0.2])
zfit = model(r, *params)
mask = r >= 50.0
residuals = z[mask] - model(r[mask], *params)
var = residuals.var(ddof=2)
R = diag([var, var])

# TODO: Define initial mean of state vector xv0
xv0  = np.array([x[0], y[0], (x[1]-x[0])/(t[1]-t[0]), (y[1] - y[0])/((t[1]-t[0]))])  # Example initial state [x_position, y_position, x_velocity, y_velocity]

# TODO: Define initial covariance of state vector P0
P0 = diag([1, 1, 0.1, 0.1])

# TODO: Define motion model matrix A
A = np.array([[1, 0, t[1]-t[0],         0],
              [0, 1,         0, t[1]-t[0]],
              [0, 0,         1,         0],
              [0, 0,         0,         1]])





def gv_func(xv, uv):
    """
    Motion model

    Parameters
    ----------
    `xv` state vector
    `uv` control vector

    Returns
    -------
    `xvp` predicted state vector

    """
    # TODO: Return predicted state vector using motion model
    xvp = A @ xv  # Assuming no control input, the predicted state is obtained by applying the motion model matrix A to the current state vector xv
    return xvp


def hv_func(xv):
    """
    Sensor model in terms of state vector

    Parameters
    ----------
    `xv` state vector

    Returns
    -------
    `zv` predicted measurement vector

    """
    x, y = xv[0], xv[1]
    r1 = sqrt((x - xr1)**2 + (y - yr1)**2)
    r2 = sqrt((x - xr2)**2 + (y - yr2)**2)

    a, b = params
    z1_pred = a + b * r1
    z2_pred = a + b * r2
    return array((z1_pred, z2_pred))


def C_func(xv):
    """
    Sensor model Jacobian evaluated at state estimate

    Parameters
    ----------
    `xv` state vector estimate to linearise about

    Returns
    -------
    `C` Jacobian matrix evaluated at state estimate

    """
    x, y = xv[0], xv[1]
    r1 = sqrt((x - xr1)**2 + (y - yr1)**2)
    r2 = sqrt((x - xr2)**2 + (y - yr2)**2)

    a, b = params

    C = zeros((2, 4))
    C[0, 0] = b * (x - xr1) / r1
    C[0, 1] = b * (y - yr1) / r1
    C[1, 0] = b * (x - xr2) / r2
    C[1, 1] = b * (y - yr2) / r2
    return C


N = len(t)

# Measurements
measurements = array((z1, z2))

# There is no control input
uv = 0

# ekf = EKF(xv0, P0)

# for n in range(N):

#     # TODO: Determine process noise covariance matrix Q

#     ekf.predict(uv, A, gv_func, Q)

#     zv = measurements[:, n]

#     # TODO: Handle measurement outliers

#     # TODO: Determine sensor noise covariance matrix R

#     C = C_func(ekf.xv)
#     ekf.update(zv, C, hv_func, R)

#     # TODO: Save history of state mean and covariance for plotting

# # TODO: Plot results

def check_jacobian(xv, eps=1e-5):
    C_analytic = C_func(xv)
    C_numeric = np.zeros((2, 4))
    for i in range(4):
        dx = np.zeros(4)
        dx[i] = eps
        C_numeric[:, i] = (hv_func(xv + dx) - hv_func(xv - dx)) / (2 * eps)
    print("Analytic:\n", C_analytic)
    print("Numeric:\n", C_numeric)
    print("Max diff:", np.max(np.abs(C_analytic - C_numeric)))

check_jacobian(xv0)
