import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Load calibration data
data = np.loadtxt('partC\lidar_cal.csv', delimiter=',', skiprows=1)
d_true, d_meas = data[:, 0], data[:, 1]


# --- Fit model ---
# Start simple: linear. Check residuals after — if there's curvature, go quadratic.
def model(d_meas, a, b):
    return a + b * d_meas

# Exclude readings at/near the sensor's max range (saturation)
valid = (d_meas > 0.150) & (d_meas < 5.9)   # was: valid = d_meas < 5.9  # a hair under the 6.000 m spec, tune based on where saturation starts
d_true_fit = d_true[valid]
d_meas_fit = d_meas[valid]

params, cov = curve_fit(model, d_meas_fit, d_true_fit)
a, b = params
d_fit = model(d_meas, *params)
residuals = d_true - d_fit

# --- Outlier rejection (optional, per guide) ---
mask = np.abs(residuals) < 5 * np.std(residuals)
if not mask.all():
    params, cov = curve_fit(model, d_meas[mask], d_true[mask])
    a, b = params
    d_fit = model(d_meas, *params)
    residuals = d_true - d_fit

stats_mask = valid & mask
sigma2 = np.var(residuals[stats_mask])
max_residual = np.max(np.abs(residuals[stats_mask]))
print(f"a={a:.4f}, b={b:.4f}, residual variance={sigma2:.6f}, std={np.sqrt(sigma2):.4f}, max residual={max_residual:.4f}")

# --- Plot 1: calibration fit ---
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(d_meas, d_true, s=8, alpha=0.5, label='Calibration data')
order = np.argsort(d_meas)
ax.plot(d_meas[order], d_fit[order], 'r-', label=f'Fit: y = {a:.2f} + {b:.2f}·distance measured')
ax.set_xlabel('Measured distance (m)')
ax.set_ylabel('True distance (m)')
# ax.set_title('LIDAR calibration')
ax.legend()
plt.tight_layout()
plt.savefig('lidar_calibration_fit.png', dpi=150)

# --- Plot 2: residuals ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(d_true, residuals, s=8, alpha=0.5)
ax.axhline(0, color='k', linewidth=0.8)
ax.set_xlim(0.15, 6)
ax.set_ylim(-0.25,0.25)
ax.set_xlabel('True distance (m)')
ax.set_ylabel('Residual (m)')
ax.set_title('Calibration res/iduals')
plt.tight_layout()
plt.savefig('lidar_calibration_residuals.png', dpi=150)
print(max(d_true))
plt.show()