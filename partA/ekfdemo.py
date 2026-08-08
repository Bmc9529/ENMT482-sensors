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


print(f'Calibration parameters: a = {params[0]:.3f}, b = {params[1]:.3f}')
print(f'Calibration variance: {var:.3f}')


# TODO: Define initial mean of state vector xv0
xv0  = np.array([x[0], y[0], (x[1]-x[0])/(t[1]-t[0]), (y[1] - y[0])/((t[1]-t[0]))])  # Example initial state [x_position, y_position, x_velocity, y_velocity]
# TODO: Define initial covariance of state vector P0


# TODO: Define motion model matrix A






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

    # TODO: Calculate z1 and z2 using sensor model and beacon positions
    return array((z1, z2))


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

    # TODO: Calculate Jacobian matrix to linearise sensor model and
    # evaluate at xv to find C.

    return C


N = len(t)

# Measurements
measurements = array((z1, z2))

# There is no control input
uv = 0

ekf = EKF(xv0, P0)

for n in range(N):

    # TODO: Determine process noise covariance matrix Q

    ekf.predict(uv, A, gv_func, Q)

    zv = measurements[:, n]

    # TODO: Handle measurement outliers

    # TODO: Determine sensor noise covariance matrix R

    C = C_func(ekf.xv)
    ekf.update(zv, C, hv_func, R)

    # TODO: Save history of state mean and covariance for plotting

# TODO: Plot results
