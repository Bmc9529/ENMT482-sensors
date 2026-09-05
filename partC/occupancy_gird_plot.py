import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable


CELL_SIZE = 0.05 # metres per cell

LOG_ODDS_OCCUPIED = np.log(0.8 / 0.1)   # log-odds increment for an occupied hit
LOG_ODDS_FREE = np.log(0.1 / 0.8)  # log-odds increment for a free cell along the ray
L_MAX = 10.0


def world_to_grid(world_x, world_y, grid_origin, cell_size):
    """Convert world to a grid. Use floor (not int/truncation) so points
    just below the origin correctly fall outside the grid instead of
    aliasing into row/col 0."""
    col = int(np.floor((world_x - grid_origin[0]) / cell_size))
    row = int(np.floor((world_y - grid_origin[1]) / cell_size))
    return row, col


def bresenham_algorithm(initial_row, initial_col, final_row, final_col):
    """Bresenhams algorithm across grid to find free space along LIDAR ray"""
    cells = []

    drow = abs(final_row - initial_row)
    dcol = abs(final_col - initial_col)

    row_step = 1 if initial_row < final_row else -1
    col_step = 1 if initial_col < final_col else -1

    current_row, current_col = initial_row, initial_col

    #find dominant direction
    if dcol > drow:
        error = dcol / 2.0
        while current_col != final_col:
            cells.append((current_row, current_col))
            error -= drow
            if error < 0:
                current_row += row_step
                error += dcol
            current_col += col_step
    else:
        error = drow / 2.0
        while current_row != final_row:
            cells.append((current_row, current_col))
            error -= dcol
            if error < 0:
                current_col += col_step
                error += drow
            current_row += row_step

    cells.append((final_row, final_col))  # include final cell
    return cells


lidar_cal = np.loadtxt('partC\lidar_cal.csv', delimiter=',', skiprows=1)
lidar_scans = np.loadtxt('partC\lidar_scans.csv', delimiter=',', skiprows=1)

true_dist = lidar_cal[:, 0]
measured_dist = lidar_cal[:, 1]

# sensor values clamped below 0.15m and above 6.0m
measurement_in_range = (measured_dist > 0.150) & (measured_dist < 6.000)

#line mapping measured to true distance [slope, intercept]
calibration_coeffs = np.polyfit(measured_dist[measurement_in_range], true_dist[measurement_in_range], 1)

range_mm = lidar_scans[:, 3]
range_m = range_mm / 1000  # raw range mm -> m (same units as lidar_cal measured_dist)
range_corrected = np.polyval(calibration_coeffs, range_m)

# valid range mask.
valid = (range_mm > 150.0) & (range_mm < 6000.0)


# --- Build occupancy grid ---
xpos, ypos, heading_angle, scan_angle = lidar_scans[:, 0], lidar_scans[:, 1], lidar_scans[:, 2], lidar_scans[:, 4]

world_angle = np.radians(heading_angle + scan_angle)

# comupte lidar endpoint
lidar_end_x = xpos + range_corrected * np.cos(world_angle)
lidar_end_y = ypos + range_corrected * np.sin(world_angle)

n_cols = 201
n_rows = 51

# Origin must cover BOTH the robot trajectory AND the LIDAR endpoints, not
# just the robot path. The endpoints extend well beyond the robot's own
# x/y range (e.g. down to x~0, y~-0.06), so using xpos.min()/ypos.min()
# alone silently clips real wall hits out of the grid (~100 points here).
x_extent_min = min(xpos.min(), lidar_end_x[valid].min())
x_extent_max = max(xpos.max(), lidar_end_x[valid].max())
y_extent_min = min(ypos.min(), lidar_end_y[valid].min())
y_extent_max = max(ypos.max(), lidar_end_y[valid].max())

assert x_extent_max - x_extent_min <= n_cols * CELL_SIZE, \
    f"x extent {x_extent_max - x_extent_min:.3f} m exceeds grid width {n_cols*CELL_SIZE} m"
assert y_extent_max - y_extent_min <= n_rows * CELL_SIZE, \
    f"y extent {y_extent_max - y_extent_min:.3f} m exceeds grid height {n_rows*CELL_SIZE} m"

# Small safety margin so points exactly at the extent don't land on/outside
# the boundary due to floating point. y has very little slack (~2 cm total)
# so keep this small.
origin = (x_extent_min - 0.05, y_extent_min - 0.01)

#initialise grid
log_odds = np.zeros((n_rows, n_cols))

for i in range(len(lidar_scans)):
    if not valid[i]:
        continue

    #convert robot position to grid coord 
    initial_row, initial_col = world_to_grid(xpos[i], ypos[i], origin, CELL_SIZE)
    final_row, final_col = world_to_grid(lidar_end_x[i], lidar_end_y[i], origin, CELL_SIZE)

    if not (0 <= initial_row < n_rows and
            0 <= initial_col < n_cols and 
            0 <= final_row < n_rows and
            0 <= final_col < n_cols):
        continue

    cells = bresenham_algorithm(initial_row, initial_col, final_row, final_col)

    #mark free cells before the final cell that was hit
    for row, col in cells[:-1]:
        log_odds[row, col] = max(log_odds[row, col] + LOG_ODDS_FREE, -L_MAX)

    #mark final cell as occupied
    log_odds[final_row, final_col] = min(log_odds[final_row, final_col] + LOG_ODDS_OCCUPIED, L_MAX)

occupancy_probability_grid  = 1 - 1 / (1 + np.exp(log_odds)) #convert back to probability

fig, ax = plt.subplots(figsize=(8, 8))
image = ax.imshow(
    occupancy_probability_grid ,
    origin='lower',
    cmap='Greys',
    extent=[origin[0], origin[0] + n_cols * CELL_SIZE, origin[1], origin[1] + n_rows * CELL_SIZE],
)
ax.plot(xpos, ypos, 'r-', linewidth=1, label='robot path')
ax.legend(loc='upper center', bbox_to_anchor=(1.0, -0.12), ncol=1)
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title('Occupancy grid from LIDAR scans')

# Attach the colorbar to the image's actual plotted size rather than the
# full (square) axes, so it doesn't dwarf the map now that the grid is a
# wide, short rectangle.
divider = make_axes_locatable(ax)
cax = divider.append_axes('right', size='5%', pad=0.1)
fig.colorbar(image, cax=cax, label='P(occupied)')

# --- Point cloud map (raw LIDAR hits, no gridding) ---
fig2, ax2 = plt.subplots(figsize=(8, 8))
ax2.scatter(lidar_end_x[valid], lidar_end_y[valid], s=0.5, c='k', alpha=0.5, label='LIDAR points')
ax2.plot(xpos, ypos, 'r-', linewidth=1, label='robot path')
ax2.set_xlabel('x (m)')
ax2.set_ylabel('y (m)')
ax2.set_title('LIDAR point cloud map')
ax2.set_aspect('equal')
ax2.legend()
# plt.show()

fig.savefig('partC\occupancy_grid_fixed.png', dpi=150, bbox_inches='tight')
fig2.savefig('partC\pointcloud_fixed.png', dpi=150, bbox_inches='tight')