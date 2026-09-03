"""Particle filter sensor and motion model implementations.

M.P. Hayes and M.J. Edwards,
Department of Electrical and Computer Engineering
University of Canterbury
"""

import numpy as np
from numpy import cos, sin, tan, arccos, arcsin, arctan2, sqrt, exp
from numpy.random import randn
from utils import gauss, wraptopi, angle_difference

# All values are tuned arbitrarily vaues, started small and increased.
alpha1_rotating_noise_rot = 0.02        # tune this value
alpha2_rotating_noise_trans = 0.005     # small; data unreliable, keep low
alpha3_translating_noise_trans = 0.15     
alpha4_translating_noise_rot = 0.005    # keep small


# ASSUME THAT var(x) = var(y), and independent, then var(r) = var(x or y)
# thus because we were told var(x) = k*r^2, then var(r) = k*r^2, and var(theta) = k
# Aka gaussian Isotropic noise
beacon_variance_measurement_gain = 0.03  # smaller seemed better



def sample(var):
    """Calculates a normal distribution for the modtion model, samples from a guass
    
    Parameters
    ----------        
    var: variance
    
    Returns
    -------
    random sample
    """
    return randn() * sqrt(var)

def motion_model(particle_poses, speed_command, odom_pose, odom_pose_prev, dt):
    """Apply motion model and return updated array of particle_poses.

    Parameters
    ----------

    particle_poses: an M x 3 array of particle_poses where M is the
    number of particles.  Each pose is (x, y, theta) where x and y are
    in metres and theta is in radians.

    speed_command: a two element array of the current commanded speed
    vector, (v, omega), where v is the forward speed in m/s and omega
    is the angular speed in rad/s.

    odom_pose: the current local odometry pose (x, y, theta).

    odom_pose_prev: the previous local odometry pose (x, y, theta).

    dt is the time step (s).

    Returns
    -------
    An M x 3 array of updated particle_poses.

    """


    M = particle_poses.shape[0] # in the map frame
    #odomety is in the map frame
    ##sepeed is in the robot frame
    delta_odom = odom_pose - odom_pose_prev
    
    delta_trans_x, delta_trans_y = delta_odom[:2]
    delta_rot = delta_odom[2]
    
    rot_1 = angle_difference(odom_pose_prev[2], arctan2(delta_trans_y, delta_trans_x))   # wrapped - OK
    range_robot = sqrt(delta_trans_y**2 + delta_trans_x**2)
    rot_2 = delta_rot - rot_1                                                              # PLAIN - fix

    # TODO.  For each particle calculate its predicted pose plus some
    # additive error to represent the process noise.  With this demo
    # code, the particles move in the -y direction with some Gaussian
    # additive noise in the x direction.  Hint, to start with do not
    # add much noise.

    # apply noise in here becuase each particle needs to get a differnet noise deistribution
    
    for particle_m in range(M):
        estimated_rot_1 = rot_1 - sample(alpha1_rotating_noise_rot*rot_1**2 + alpha2_rotating_noise_trans*range_robot**2)
        estimated_trans = range_robot - sample(alpha3_translating_noise_trans*range_robot**2 + alpha4_translating_noise_rot*(rot_1**2 + rot_2**2))
        estimated_rot_2 = rot_2 - sample(alpha1_rotating_noise_rot*rot_2**2 + alpha2_rotating_noise_trans*range_robot**2)

        angle = particle_poses[particle_m, 2]
        particle_poses[particle_m, 2] = wraptopi(angle + estimated_rot_1 + estimated_rot_2)   # wrap FINAL only
        particle_poses[particle_m, 0] += estimated_trans * cos(angle + estimated_rot_1)
        particle_poses[particle_m, 1] += estimated_trans * sin(angle + estimated_rot_1)     

    return particle_poses


def sensor_model(particle_poses, beacon_pose, beacon_loc):
    """Apply sensor model and return particle weights.

    Parameters
    ----------
    
    particle_poses: an M x 3 array of particle_poses (in the map
    coordinate system) where M is the number of particles.  Each pose
    is (x, y, theta) where x and y are in metres and theta is in
    radians.

    beacon_pose: the measured pose of the beacon (x, y, theta) in the
    robot's camera coordinate system.

    beacon_loc: the pose of the currently visible beacon (x, y, theta)
    in the map coordinate system.

    Returns
    -------
    An M element array of particle weights.  The weights do not need to be
    normalised.

    """

    M = particle_poses.shape[0]
    particle_weights = np.zeros(M)
    
    # TODO.  For each particle calculate its weight based on its pose,
    # the relative beacon pose, and the beacon location.

    ### Is this the robot?
    robot_range_to_beacon = sqrt((beacon_pose[0])**2 + beacon_pose[1]**2)
    robot_local_angle_to_beacon = arctan2(beacon_pose[1], beacon_pose[0])  # in robot frame
    
    for particle_m in range(M):
        dx_G = beacon_loc[0] - particle_poses[particle_m, 0]
        dy_G = beacon_loc[1] - particle_poses[particle_m, 1]
        
        particle_range_to_beacon = sqrt(dx_G**2 + dy_G**2)
        particle_local_angle_to_beacon = angle_difference(particle_poses[particle_m, 2], arctan2(dy_G, dx_G))

        range_estimate_variance = beacon_variance_measurement_gain * particle_range_to_beacon ** 2 
        angle_estimate_variance = beacon_variance_measurement_gain # because of math we stated already
        
        range_diff = particle_range_to_beacon - robot_range_to_beacon
        angle_diff = angle_difference(robot_local_angle_to_beacon, particle_local_angle_to_beacon)

        distribution_range = gauss(range_diff, 0, sqrt(range_estimate_variance))
        distribution_angle = gauss(angle_diff, 0, sqrt(angle_estimate_variance))
        particle_weights[particle_m] = distribution_angle * distribution_range
        
    return particle_weights
