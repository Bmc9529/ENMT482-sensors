"""
Demonstrate an extended Kalman filter for a two-beacon range sensor.

The script first calibrates the constant-noise Ankh sensor, compares EKF,
sensor-only, and dead-reckoning estimates, then calibrates and runs the
range-dependent-noise Nakh sensor on ``test.csv``.

M.P. Hayes UCECE

See ekf.py and section 11.4.1 in ENMT482 course reader for details
"""
import matplotlib.pyplot as plot
import numpy as np
from numpy import sqrt, zeros, array, loadtxt, diag
from scipy.optimize import curve_fit

from ekf import EKF


t, x, y, z1, z2 = loadtxt('partA\\training.csv', skiprows=1, delimiter=',').T

# Both beacons are fixed on the x-axis, which makes range-to-position recovery
# possible when both measurements are available.
xr1, yr1 = 0, 0
xr2, yr2 = 1000, 0


# TODO: [Check] Define initial mean of state vector xv0

# TODO: [Check] Define initial covariance of state vector P0

# TODO: [Check] Define motion model matrix A


# This was at the bottom in michaels code
N = len(t)

# US
dt = t[1] - t[0]  # Time step

#state transition matrix for constant velocity model
A = np.array([  [1,     0,         dt,        0],
                [0,     1,         0,         dt],
                [0,     0,         1,         0],
                [0,     0,         0,         1]])

# Initial coveriance guesses, assuming correlation = 0
P0 = diag([1, 1, 0.1, 0.1])

xv0  = np.array([
    x[0], 
    y[0], 
    (x[1]-x[0])/(dt), 
    (y[1] - y[0])/(dt)]
    )  # Example initial state [x_position, y_position, x_velocity, y_velocity]


# process noise coveriance transormation matrix F (for Q = F Cov_A F^T)
#  | var(x)        sigma(xy)   sigma(x*u_x)    sigma(x*u_y)
#  | sigma(xy)     var(y)      sigma(y*u_x)    sigma(y*u_y)
#  | sigma(x*u_x)     sigma(xy)   var(u_x)        sigma(x*u_y)
#  | sigma(xy)     sigma(xy)   sigma(u_x)        sigma(x*u_y)
F = np.array([  
                [1/2*dt**2,         0],
                [0,         1/2*dt**2],
                [dt,                0],
                [0,                 dt],
            ])
# The course notes list this F process-noise vector with its position and
# velocity rows swapped ([velocity, position] instead of [position, velocity]).
# The order below is the corrected [position, position, velocity, velocity].

# Mich
measurements = array((z1, z2))



def beacon_ranges(xv):
    """Return the ranges from the state's (x, y) position to each beacon."""
    x, y = xv[0], xv[1]
    range_to_beacon1 = sqrt((x - xr1)**2 + (y - yr1)**2)
    range_to_beacon2 = sqrt((x - xr2)**2 + (y - yr2)**2)
    return range_to_beacon1, range_to_beacon2


def model(r, a, b):
    """Return the calibrated sensor response, including its 50 m dead zone."""
    return linear_plain(r, a, b) * (r >= 50.0)


def linear_plain(r, a, b):
    """Plain line a + b*r (used to fit variance vs range)."""
    return a + b * r


def quadratic_model(r, a, b, c):
    """Quadratic a + b*r + c*r**2 (used to fit variance vs range)."""
    return a + b * r + c * r ** 2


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
    # TODO: [CHECK] Return predicted state vector using motion model


    # The demo has no acceleration command, so ``uv`` is normally all zeros.
    return A @ xv + uv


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
    # TODO: [CHECK] Calculate z1 and z2 using sensor model and beacon positions

    # The sensor measures range from the estimated position to each beacon.
    r1, r2 = beacon_ranges(xv)

    a, b = params  # Set by find_R_from_residuals before the EKF is run.

    z1_pred = a + b * r1 
    z2_pred = a + b * r2 

    return array((z1_pred, z2_pred))


def C_func(xv):
    x, y = xv[0], xv[1]
    r1, r2 = beacon_ranges(xv)
    a, b = params

    C = zeros((2, 4))
    
    C[0, 0] = b * (xv[0] - xr1) / r1
    C[0, 1] = b * (xv[1] - yr1) / r1

    C[1, 0] = b * (xv[0] - xr2) / r2
    C[1, 1] = b * (xv[1] - yr2) / r2
    

    return C

def predict_and_update(ekf, uv, A, gv_func, Q, measurements,
                       C_func, hv_func, R, N,
                       xv_hist, P_hist, K_hist):

    """Run the EKF while ignoring unavailable and statistically unlikely data."""
    for n in range(1, N):

        # TODO: [CHECK]Determine process noise covariance matrix Q
        ekf.predict(uv, A, gv_func, Q)

        zv = measurements[:, n]

        # DONE: Handle measurement outliers
        # A zero measurement means that beacon is occluded or out of range.
        ok = zv != 0

        # TODO: [CHECK] Determine sensor noise covariance matrix R
        
        h = hv_func(ekf.xv)
        C = C_func(ekf.xv)

        # TODO: [CHECK] Save history of state mean and covariance for plotting

        # R can be constant (Ankh) or state-dependent (Nakh). Converting here
        # also gives the indexing below a concrete matrix representation.
        R_now = np.asarray(R(ekf.xv) if callable(R) else R)

        # Gate each beacon independently so one bad reading cannot spoil the
        # update from a good beacon.
        for beacon in range(len(ok)):

            if ok[beacon]:

                S = (
                    C[beacon] @ ekf.P @ C[beacon].T
                    + R_now[beacon, beacon]
                )

                innov = zv[beacon] - h[beacon]

                # Normalised squared innovation: large values are unlikely
                # under the current state and measurement-noise model.
                d2 = innov**2 / S

                if d2 >= 9:
                    ok[beacon] = False

        # Update with whichever visible measurements passed the outlier gate.
        if np.any(ok):

            idx = np.where(ok)[0]

            ekf.update(
                zv[idx],
                C[idx],
                lambda xv, I=idx: hv_func(xv)[I],
                R_now[np.ix_(idx, idx)]
            )

            for col, j in enumerate(idx):
                K_hist[n, :, j] = ekf.K[:, col]

        # Preserve estimates for the error and uncertainty plots.
        xv_hist[n] = ekf.xv
        P_hist[n] = ekf.P


def hv_func_nakh(xv, a_n, b_n):
    """Predict Nakh ranges using its fitted linear sensor response."""
    r1, r2 = beacon_ranges(xv)
    return array((a_n + b_n * r1, a_n + b_n * r2))

def C_func_nakh(xv, b_n):
    """Return the Nakh measurement Jacobian at the current state."""
    x, y = xv[0], xv[1]
    r1, r2 = beacon_ranges(xv)

    C = zeros((2, 4))
    C[0, 0] = b_n * (x - xr1) / r1
    C[0, 1] = b_n * (y - yr1) / r1
    C[1, 0] = b_n * (x - xr2) / r2
    C[1, 1] = b_n * (y - yr2) / r2
    return C

def R_func_nakh(xv, s0, s1):
    """Return the Nakh measurement noise covariance; std grows linearly with range."""
    r1, r2 = beacon_ranges(xv)
    sigma1 = s0 + s1 * r1
    sigma2 = s0 + s1 * r2
    return diag([sigma1**2, sigma2**2])


def inverse_hv_func(zv):
    """
    Inverse sensor model in terms of measurement vector
    Parameters
    ----------
    `zv` measurement vector
    Returns
    -------
    `xv` predicted state vector
    """
    z1, z2 = zv
    a, b = params
    r1 = (z1 - a) / b
    r2 = (z2 - a) / b

    # Beacons lie on the x-axis (yr1 = yr2 = 0): radical line is vertical, so solve x first
    x = (r1**2 - r2**2 + xr2**2 - xr1**2) / (2 * (xr2 - xr1))

    disc = r1**2 - (x - xr1)**2
    if disc < 0:                                  # circles don't reach: no fix
        return array((np.nan, np.nan, 0, 0))
    y = yr1 + np.sqrt(disc)                        # + = upper crossing (drone flies at y>0)

    return array((x, y, 0, 0))


def dead_reckoning(xv0, dt, N):
    """
    Dead reckoning using constant velocity model.
    Parameters
    ----------
    `xv0` initial state vector
    `dt` time step
    `N` number of steps
    Returns
    -------
    `xv_hist` history of state vectors
    """
    xv_hist = np.zeros((N, 4))
    xv_hist[0] = xv0
    for n in range(1, N):
        xv_hist[n] = gv_func(xv_hist[n-1], np.zeros(4))  # No control input
    return xv_hist


def plot_errors(t, err_x, err_y, P_hist):
    """
    Plot EKF position estimation errors with 3-sigma bounds.

    Parameters
    ----------
    `t` time vector
    `err_x` error in x position
    `err_y` error in y position
    `P_hist` history of covariance matrices

    """
    
    sigma_x = np.sqrt(P_hist[:, 0, 0])
    sigma_y = np.sqrt(P_hist[:, 1, 1])
    fig, (ax1, ax2) = plot.subplots(2, 1, sharex=True)
    fig.suptitle('EKF Position Estimation Errors')
    ax1.plot(t, err_x, label='Error in x')
    ax1.fill_between(t, -3*sigma_x, 3*sigma_x, color='gray', alpha=0.5, label='3-sigma bounds')
    ax1.set_ylabel('Error in x (m)')
    ax1.legend()
    ax2.plot(t, err_y, label='Error in y')
    ax2.fill_between(t, -3*sigma_y, 3*sigma_y, color='gray', alpha=0.5, label='3-sigma bounds')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Error in y (m)')
    ax2.legend()


def plot_errors_all(t, ekf_ex, ekf_ey, sen_ex, sen_ey, dr_ex, dr_ey, P_hist):
    sigma_x = np.sqrt(P_hist[:, 0, 0])
    sigma_y = np.sqrt(P_hist[:, 1, 1])
    fig, ax = plot.subplots(2, 2, figsize=(12, 7), sharex=True)

    rows = [('x', ekf_ex, sen_ex, dr_ex, sigma_x),
            ('y', ekf_ey, sen_ey, dr_ey, sigma_y)]

    for i, (lab, eek, esen, edr, sig) in enumerate(rows):
        for j in range(2):                       # col 0 = zoom, col 1 = full
            a = ax[i, j]
            a.axhline(0, color='k', lw=0.5)
            a.plot(t, edr,  color='tab:red',    lw=1,   label='Dead reckoning')
            a.plot(t, esen, color='tab:orange', ms=3, label='Sensor only')
            a.plot(t, eek,  color='tab:blue',   lw=1.5, label='EKF')
            
            a.set_ylabel(f'{lab} error (m)')
            a.set_ylim([-5, 5] if j == 0 else [-50, 50])
            
            if i == 0: a.set_title(['Zoomed (±5 m)', 'Full scale'][j]) 
            if i == 1: a.set_xlabel('Time (s)')
    ax[0, 0].legend(fontsize=8, loc='upper right')
    fig.suptitle('Position error vs time — EKF, sensor-only, dead-reckoning')
    fig.tight_layout()


def plot_trajectory(axes, x, y, xt, yt, visibility, label=None):
    """One estimated trajectory over the true path, coloured by beacon visibility."""
    if len(visibility) != len(x):
        raise ValueError("visibility must match x, y length")
    axes.plot(xt, yt, '-', color='gray', alpha=0.4, label='True')     # reference path
    colours = np.array(['red', 'orange', 'blue'])                     # 0, 1, 2 visible
    vis = np.clip(visibility, 0, 2).astype(int)
    axes.scatter(x, y, s=8, c=colours[vis], label=label)
    axes.set_xlabel('x (m)')
    axes.set_ylabel('y (m)')
    axes.set_title(label)
    axes.legend(fontsize=8)


def plot_trajectory_all_estimations(x, y, xv_hist, sensor_xy, dr_hist, visibility):
    fig, ax = plot.subplots(2, 2, figsize=(12, 7))
    fig.suptitle('Trajectories coloured by beacon visibility (red=0, orange=1, blue=2)')

    plot_trajectory(ax[0, 0], xv_hist[:, 0],  xv_hist[:, 1],  x, y, visibility, 'EKF')
    plot_trajectory(ax[0, 1], sensor_xy[:, 0], sensor_xy[:, 1], x, y, visibility, 'Sensor only')
    plot_trajectory(ax[1, 0], dr_hist[:, 0],  dr_hist[:, 1],  x, y, visibility, 'Dead reckoning')

    # bottom-right: all three overlaid, no colour coding
    a = ax[1, 1]
    a.plot(x, y, '-', color='gray', alpha=0.4, label='True')
    a.plot(xv_hist[:, 0],  xv_hist[:, 1],  label='EKF')
    a.plot(sensor_xy[:, 0], sensor_xy[:, 1], ms=3, label='Sensor only')
    a.plot(dr_hist[:, 0],  dr_hist[:, 1],  label='Dead reckoning')
    a.set_xlabel('x (m)')
    a.set_ylabel('y (m)')
    a.set_title('All estimations')
    a.legend(fontsize=8)

    fig.tight_layout()


def plot_kalman_gain(t, K_hist):
    fig, axg = plot.subplots(2)
    a1 = axg[0]
    a2 = axg[1]
    a1.plot(t, K_hist[:, 0, 0], label='K[x, beacon1]')
    a1.plot(t, K_hist[:, 1, 0], label='K[y, beacon1]')
    a2.plot(t, K_hist[:, 0, 1], label='K[x, beacon2]')
    a2.plot(t, K_hist[:, 1, 1], label='K[y, beacon2]')

    a2.set_xlabel('Time (s)')
    a1.set_ylabel('Kalman gain')
    a1.set_title('Kalman gains vs time')
    a1.legend()


def run_ekf(xv0, P0, A, gv_func, Q, measurements, C_func, hv_func, R, N):
    ekf = EKF(xv0, P0)
    xv_hist = np.zeros((N, 4))
    P_hist = np.zeros((N, 4, 4))
    K_hist = np.zeros((N, 4, 2))  # Kalman gain history

    xv_hist[0] = xv0
    P_hist[0] = P0


    predict_and_update(ekf, np.zeros(4), A, gv_func, Q, measurements, C_func, hv_func, R, N, xv_hist, P_hist, K_hist)

    return xv_hist, P_hist, K_hist    



def find_process_noise_covariance(x, y, dt):
    vx = np.diff(x) / dt
    vy = np.diff(y) / dt

    v = np.sqrt(vx**2 + vy**2)
    acc = np.diff(v) / dt

    var_a = np.var(acc)

    Q = F @ F.T * var_a
    return Q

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

def find_R_from_residuals(r, z):
    global params

    valid = r >= 50.0

    for _ in range(5):
        params, _ = curve_fit(
            lambda r, a, b: a + b * r,
            r[valid],
            z[valid],
            p0=[-5, 0.2]
        )

        residuals = z[valid] - (params[0] + params[1] * r[valid])

        std = np.std(residuals, ddof=1)

        # Remove obvious outliers
        keep = np.abs(residuals) < 5 * std

        indices = np.where(valid)[0]
        valid[indices[~keep]] = False

    residuals = z[valid] - (params[0] + params[1] * r[valid])

    var = np.var(residuals, ddof=1)

    R = np.diag([var, var])

    return R

def rmse(e):
        return np.sqrt(np.nanmean(np.asarray(e, float)**2))

def load_file(filename):
    data = loadtxt(filename, skiprows=1, delimiter=',')
    return data.T  # Transpose to get columns as separate arrays


def plot_ankh_calibration(r, z, params):
    """Figure 1: Ankh calibration - fit and residuals."""
    a, b = params
    valid = r >= 50.0
    zfit = model(r, *params)
    resid = z[valid] - zfit[valid]

    fig, (ax1, ax2) = plot.subplots(2, 1, figsize=(8, 7))
    ax1.plot(r, z, '.', ms=2, alpha=0.3, label='Calibration data')
    ax1.plot(r[valid], zfit[valid], 'r-', lw=1.5, label='Fit: z = %.3f r %+.2f' % (b, a))
    ax1.axvline(50, color='gray', ls='--', lw=1, label='Dead zone (r < 50 m)')
    ax1.set_ylabel('Measurement z')
    ax1.set_title('Ankh sensor calibration')
    ax1.legend()
    ax1.set_xlabel('Range r (m)')

    ax2.plot(r[valid], resid, '.', ms=2, alpha=0.3)
    ax2.axhline(0, color='r', lw=1)
    ax2.set_xlabel('Range r (m)')
    ax2.set_ylabel('Residual')
    ax2.set_title('Residuals (std = %.3f, constant with range)' % resid.std(ddof=1))
    fig.tight_layout()
    


def plot_nakh_calibration(r_nakh, z_nakh, params_nakh, bin_mids, bin_vars, var_lin_params, var_quad_params):
    """Figure 2 (report): Nakh robust fit + range-dependent variance model."""
    a_n, b_n = params_nakh
    valid = (z_nakh != 0) & (r_nakh >= 50.0)
    r_valid, z_valid = r_nakh[valid], z_nakh[valid]
    residuals = z_valid - model(r_valid, *params_nakh)
    inliers = np.abs(residuals) < 3 * np.median(np.abs(residuals)) * 1.5

    fig, (ax1, ax2) = plot.subplots(2, 1, figsize=(8, 7))
    # Outliers form a faint grey background; the inliers (the real linear
    # response) are drawn on top so the trend is the thing that stands out.
    outlier_fraction = 100 * np.mean(~inliers)
    ax1.plot(r_valid[~inliers], z_valid[~inliers], '.', ms=2, color='0.8', alpha=0.25, label=f'Outliers ({outlier_fraction:.1f}%)', zorder=1)
    ax1.plot(r_valid[inliers], z_valid[inliers], '.', ms=3, color='tab:blue', alpha=0.5, label='Inliers', zorder=2)
    rline = np.linspace(50, r_valid.max(), 100)
    ax1.plot(rline, model(rline, *params_nakh), 'k-', lw=2, zorder=3, label='Robust fit: z = %.3f r %+.2f' % (b_n, a_n))
    ax1.axvline(50, color='gray', ls='--', lw=1, label='Dead zone (r < 50 m)')
    ax1.set_ylim(-20, 100)
    ax1.set_ylabel('Measurement z')
    ax1.set_title('Nakh sensor calibration')
    ax1.legend(loc='upper left')
    ax1.set_xlabel('Range r (m)')

    # Use a dense range for the fitted curves.  The quadratic correction is
    # small, so plotting only at the bin centres makes it disappear beneath
    # the nearly identical linear fit.
    variance_range = np.linspace(bin_mids.min(), bin_mids.max(), 500)
    ax2.plot(bin_mids, bin_vars, 'o', ms=4, label='Binned variance')
    ax2.plot(variance_range, linear_plain(variance_range, *var_lin_params),
             color='tab:red', lw=1.5,
             label='Linear: %.3g %+.3g r' % (var_lin_params[0], var_lin_params[1]))
    ax2.plot(variance_range, quadratic_model(variance_range, *var_quad_params),
             color='tab:green', lw=2, ls='--', zorder=3,
             label='Quadratic: %.3g %+.3g r %+.3g r$^2$' %
                   (var_quad_params[0], var_quad_params[1], var_quad_params[2]))
    ax2.set_xlabel('Range r (m)')
    ax2.set_ylabel('Measurement variance')
    ax2.set_title('Range-dependent measurement variance')
    ax2.legend()
    fig.tight_layout()




if __name__ == "__main__":
    # Calibrate both sensors before running their respective filter cases.
    r, z = load_file('partA/ankh.csv')
    r_nakh, z_nakh = load_file('partA/nakh.csv')

    R = find_R_from_residuals(r, z)

    # The process model noise is estimated from the measured training trajectory.
    Q = find_process_noise_covariance(x, y, dt)
    
    xv_hist, P_hist, K_hist = run_ekf(xv0, P0, A, gv_func, Q, measurements, C_func, hv_func, R, N)    
    
    print('final state:', xv_hist[-1])
    print('final covariance:\n', P_hist[-1])
    print('final pos std: %.3f, %.3f m' % (np.sqrt(P_hist[-1,0,0]), np.sqrt(P_hist[-1,1,1])))
    err_x_ekf = xv_hist[:, 0] - x
    err_y_ekf = xv_hist[:, 1] - y
    
    
    sensor_xy = np.full((N, 2), np.nan)
    for n in range(N):
        if z1[n] == 0 or z2[n] == 0:      
            continue
        sensor_xy[n] = inverse_hv_func(measurements[:, n])[:2]
    err_x_sen = sensor_xy[:, 0] - x
    err_y_sen = sensor_xy[:, 1] - y
    
    dr_hist = dead_reckoning(xv0, dt, N)
    err_x_dr = dr_hist[:, 0] - x
    err_y_dr = dr_hist[:, 1] - y
    
    check_jacobian(xv0)
    print('RMSE (x, y) [m]')
    print('  EKF          %.3f  %.3f' % (rmse(err_x_ekf), rmse(err_y_ekf)))
    print('  Sensor-only  %.3f  %.3f' % (rmse(err_x_sen), rmse(err_y_sen)))
    print('  Dead-reckon  %.3f  %.3f' % (rmse(err_x_dr),  rmse(err_y_dr)))
    
    plot_ankh_calibration(r,z, params)

    plot_errors(t, err_x_ekf, err_y_ekf, P_hist)
    plot_errors_all(t, err_x_ekf, err_y_ekf, err_x_sen, err_y_sen, err_x_dr, err_y_dr, P_hist)
    plot_trajectory_all_estimations(x, y, xv_hist, sensor_xy, dr_hist, visibility = (z1 != 0).astype(int) + (z2 != 0).astype(int))   # 0, 1, or 2)
    plot_kalman_gain(t, K_hist)
    
    
    
    # ================= NAKH =================
    # Robust linear fit of the response (Nakh data has ~12% gross outliers).
    valid = z_nakh != 0
    r_valid, z_valid = r_nakh[valid], z_nakh[valid]
    params_nakh, _ = curve_fit(model, r_valid, z_valid, p0=[-5, 0.2],
                               method='trf', loss='soft_l1', f_scale=1.0)
    a_n, b_n = params_nakh

    # Keep the clean core of the residuals for noise characterisation.
    residuals = z_valid - model(r_valid, *params_nakh)
    inliers = np.abs(residuals) < np.std(residuals) * 0.15
    r_inliers, resid_inliers = r_valid[inliers], residuals[inliers]

    # Variance grows with range: bin the residuals over distance (5 m bins from
    # 50 m up) and take the variance within each bin.
    bin_size = 5.0
    bin_edges = np.arange(50.0, r_inliers.max() + bin_size, bin_size)
    bin_mids, bin_vars = [], []
    for bin_lo, bin_hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (r_inliers >= bin_lo) & (r_inliers < bin_hi)
        bin_residuals = resid_inliers[in_bin]
        if bin_residuals.size > 1:
            bin_mids.append((bin_lo + bin_hi) / 2)
            bin_vars.append(bin_residuals.var(ddof=1))
    bin_mids = np.array(bin_mids)
    bin_vars = np.array(bin_vars)

    # Fit variance(r) with both a linear and a quadratic model (report).
    var_lin_params, _ = curve_fit(linear_plain, bin_mids, bin_vars)
    var_quad_params, _ = curve_fit(quadratic_model, bin_mids, bin_vars)
    print('Nakh variance linear params    =', var_lin_params)
    print('Nakh variance quadratic params =', var_quad_params)

    # sigma(r) = s0 + s1*r for the EKF's state-dependent R (R_func_nakh).
    s1, s0 = np.polyfit(bin_mids, np.sqrt(bin_vars), 1)
    print('Nakh sigma(r) = %.4f + %.5f r' % (s0, s1))

    plot_nakh_calibration(r_nakh, z_nakh, params_nakh, bin_mids, bin_vars,
                          var_lin_params, var_quad_params)
    

    print('Nakh: a=%.3f b=%.4f  sigma(r)=%.4f+%.5f r' % (a_n, b_n, s0, s1))
    # The test set has no ground truth, so initialise it by trilaterating its
    # first pair of valid range measurements.
    tt, tz1, tz2 = load_file('partA/test.csv')
    
    test_meas = array((tz1, tz2))
    r1_0 = (tz1[0]-a_n)/b_n; r2_0 = (tz2[0]-a_n)/b_n
    x0 = (r1_0**2 - r2_0**2 + xr2**2 - xr1**2) / (2*(xr2-xr1))
    y0 = yr1 + sqrt(r1_0**2 - (x0-xr1)**2)
    xv0_test = array([x0, y0, 0, 0])
    P0_test = diag([50, 50, 50, 50])            # large: shaky seed
    Nt = len(tt)

    xv_n, P_n, K_n = run_ekf(
        xv0_test, P0_test, A, gv_func, Q, test_meas,
        lambda xv: C_func_nakh(xv, b_n),
        lambda xv: hv_func_nakh(xv, a_n, b_n),
        lambda xv: R_func_nakh(xv, s0, s1),
        Nt)
    print('Nakh final pos std: %.3f, %.3f m' % (np.sqrt(P_n[-1,0,0]), np.sqrt(P_n[-1,1,1])))
    fig, (a1, a2) = plot.subplots(1, 2, figsize=(12,5))
    
    a1.plot(xv_n[:,0], xv_n[:,1], '.-', ms=3)
    a1.plot(xv_n[0,0], xv_n[0,1], 'go', label='start')
    a1.plot([xr1,xr2],[yr1,yr2],'rs', label='beacons')
    a1.set_xlabel('x (m)')
    a1.set_ylabel('y (m)')
    a1.set_title('Nakh EKF path (test.csv)')
    a1.legend()
    
    a2.plot(tt, np.sqrt(P_n[:,0,0]), label='x std') 
    a2.plot(tt, np.sqrt(P_n[:,1,1]), label='y std')
    a2.set_xlabel('Time (s)')
    a2.set_ylabel('Position std (m)')
    a2.set_title('Uncertainty vs time')
    a2.legend()
    fig.tight_layout()
    plot.show()