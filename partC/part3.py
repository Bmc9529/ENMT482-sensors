import numpy as np
import matplotlib.pyplot as plt


CELL_SIZE = 0.05 # metres per cell

LOG_ODDS_OCCUPIED = np.log(0.7 / 0.3)   # log-odds increment for an occupied hit
LOG_ODDS_FREE = np.log(0.3 / 0.7)  # log-odds increment for a free cell along the ray
L_MAX = 10.0


def world_to_grid(world_x, world_y, grid_origin, cell_size):
    """Convert world to a grid"""
    col = int((world_x - grid_origin[0]) / cell_size)
    row = int((world_y - grid_origin[1]) / cell_size)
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

    cells.append((final_row, initial_row))  # include final cell
    return cells


lidar_cal = np.loadtxt('partC/lidar_cal.csv', delimiter=',', skiprows=1)
lidar_scans = np.loadtxt('partC/lidar_scans.csv', delimiter=',', skiprows=1)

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

origin = (xpos.min()-1, ypos.min()) # bottom left corner plus a margin in x direction
n_cols = 201
n_rows = 51

#initialise grid
log_odds = np.zeros((n_rows, n_cols))

world_angle = np.radians(heading_angle + scan_angle)

# comupte lidar endpoint
lidar_end_x = xpos + range_corrected * np.cos(world_angle)
lidar_end_y = ypos + range_corrected * np.sin(world_angle)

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

occupancy_probability_grid  = 1 - 1 / (1 + np.exp(log_odds))

plt.figure(figsize=(8, 8))
plt.imshow(
    occupancy_probability_grid ,
    origin='lower',
    cmap='Greys',
    extent=[origin[0], origin[0] + n_cols * CELL_SIZE, origin[1], origin[1] + n_rows * CELL_SIZE],
)
plt.xlabel('x (m)')
plt.ylabel('y (m)')
plt.title('Occupancy grid from LIDAR scans')
plt.colorbar(label='P(occupied)')
plt.show()
