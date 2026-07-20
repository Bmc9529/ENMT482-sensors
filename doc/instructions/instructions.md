<!-- pandoc -f markdown -t latex assignment_brief.md -o assignment_brief.pdf -->

ENMT482 Assignment 1
====================

The the assignment will be done in groups of three.  Note, Part A is
likely to take more time and has more marks than Part B and Part C.
Note, there will be questions relating to the assignment in the exam.
So if you split up the parts between group members, ensure you
understand each of the parts.

If you are unsure how to solve these problems, read the course reader
and the guide document.


Part A (Extended Kalman filter)
-------------------------------

On the planet Hank, Khan wanted to set up a ice-cream delivery
business using flying drones.  The drones would vertically take-off,
fly with a constant speed, at a constant height, in a straight line to
the desired destination before descent.  Hank has no global navigation
system, so to localise the drone position, Khan decided to use two
radio beacons with sensors made by the Ankh corporation that output
values proportional to the distance from the drone to the associated
beacon.

To calibrate the Ankh range sensor, Khan borrowed a super-duper lidar
to provide the ground truth.  The measured results are stored in a
file `ankh.csv`.

The drones' motors are not very good; they are supposed to go at
constant speed but tend to randomly speed up and slow down.  However,
there are no angular accelerations.  Khan performed a trial of a drone
flying a straight path and measured the sensor outputs and ground
truth.  The results are stored in a file `training.csv`.

Your goal is to use an EKF to estimate the position and speed of the
drone and compare the result with the ground truth.  Code is provided
in `ekf.py` to implement the EKF equations\footnote{ See the course
reader for details.} and example code is provided in `ekfdemo.py`.
You will need to:

1. Determine a sensor model using the data in `ankh.csv`.
  From this determine the $\mathbf{C}$ matrix, the $h(x)$ function, and the
  covariance matrix, $\mathbf{R}$, describing the sensor noise.

2. Determine a motion model using the data in `training.csv`.
  From this determine the $\mathbf{A}$ matrix, the $g(x)$ function, and the
  covariance matrix, $\mathbf{Q}$, describing the sensor noise.

3. Determine the path flown by the drone using an EKF and the known starting point.

4. Determine the path flown by the drone\footnote{You will need to
  find the intersection of two circles.} using only the sensor data
  and an inverse sensor model.  Note, the radar beacons are sometimes
  occluded and give a zero result.

5. Determine the path flown by the drone using dead-reckoning and
   the known starting point (do not use the measurements).  You can determine the starting point from the first line of the training data.  You can determine the initial speed from the first two lines of the training data.

6. Plot the errors in x-positions and y-positions as functions of time
   for the three approaches.  Label and add a legend to your plots.
   Set the ranges to clearly show the salient details.

  1. Determine the mean state and covariance estimated by the EKF
    at the end of the data set.

  2. Discuss how the Kalman gains vary with time.

  3. Compare the path estimated by the EKF, with the sensor-only,
    and dead-reckoning approaches.


Khan found some cheaper sensors on Nelliexpress made by the Nakh
corporation.  Their accuracy decreases with range from the beacon.
They also produce outliers as can be seen in the calibration file
`nakh.csv`.  For these sensors, determine the sensor model, and
then use them with an EKF to determine the path of a drone from the
measured data in dataset `test.csv`.  Note, this dataset does
not have the ground truth.  Discuss your results.


Part B (Particle filter)
------------------------

I have replicated the example in Lecture 12 using a Turtlebot2 robot,
with fiducial markers for the beacons.  You can see some of these
markers placed around the Automation lab and the hallway, along the
route we used for the lab.  An image of one of these markers can be
used to estimate the six-degree-of-freedom transformation between the
robot and the marker, but for our purposes I've just kept $x$, $y$ and
rotation.  The variance of the estimate is approximately proportional
to the square of the distance between the robot and the marker.

Your task is to implement a particle filter which uses the beacon
observations and either odometry and/or commanded velocity/rotation
rate to estimate the robot's location.  You are provided with one
dataset as a CSV file (`data.csv`), containing a "true"
position from SLAM, estimated positions from odometry, the commanded
forward speed and rotation rate, and the ID and position of any beacon
observations.  When two beacons are visible to the camera, there are
two rows with the same time and position but different beacon
observations.  Additionally, you are provided with a CSV file
(`beacon_map.csv`) containing the location of each beacon.
Again, some Python example code is provided (I had to restrain myself
to not use classes).

If you wish, you may use the true position to initialise your
particles, but you must not use it after that.  For extra credit, make
your implementation robust to unknown starting positions.

In the video on Learn, I'm using the range-bearing sensor model from
the lecture notes, and my motion model applies the difference between
consecutive odometry positions to each particle with some process
noise.

The SLAM algorithm used is RTABMAP, which is generally a bit better
than `gmapping` used by the Turtlebot2.  However, it gets confused
around the identical desks.  In the example code I've just dropped the
bits where it jumps around; it is pretty good the rest of the time.

The SLAM algorithm estimates a 2-D pose for the Turtlebot $(x, y;
\theta)$, where $x$ and $y$ are in metres and $\theta$ is in radians.
The pose is of the Turtlebot's base-frame with respect to the global
map-frame.  The heading angle, $\theta$, is measured anti-clockwise
from the x-axis of the map-frame.

The odometry is estimated from a wheel encoder for each wheel and a
gyro using an EKF.  Like the SLAM estimates, the odometry provides 2-D
poses of the Turtlebot's base-frame in the map-frame.

The poses of the beacons are estimated in the camera-frame of the
Turtlebot.  This camera-frame is offset from the base-frame of the
Turtlebot.  Full 6-D poses are measured but only $(x, y; \theta)$ are
given.  Again $x$ and $y$ are in metres and $\theta$ is in radians.
The camera-frame $x$ direction is in the Turtlebot's forward direction
of travel, the $y$ direction is to its left, and $\theta$ is measured
anti-clockwise from the $x$ direction of the base-frame.



Part C (Occupancy grid)
-----------------------

The goal of this part is to create an occupancy grid map using LIDAR data.

The measured LIDAR data is stored in the file `lidar_scans.csv`.  This has
five columns:

1. Robot x position (m)

2. Robot y position (m)

3. Robot heading (degrees)

4. LIDAR range (mm)

5. LIDAR angle (degrees)

Calibration data for the LIDAR is stored in the file `lidar_cal.csv`.  This has two columns: true distance (m) and measured distance (m). The LIDAR specifications are:

* Minimum range 0.150 m

* Maximum range 6.000 m

* Range resolution 1 mm

* Angular resolution 1 degree

You will need to:

1. Plot the point cloud obtained from the LIDAR and annotate the path travelled by the robot.

2. Generate a figure of the occupancy grid using the LIDAR data.  Use a grid of size 201 $\times$ 51 with a cell size of 50 mm $\times$ 50 mm.

3. Show the occupancy grid of the Automation Lab and corridor obtained from the Turtlebot lab.

4. Discuss the results.


Report and Code Submission
--------------------------

By the submission deadline your group needs to submit a report (5000 words max., 12pt) and a zip file of your code.  You also need to submit a peer assessment document.

See the report template for what the report should include.

The peer assessments should include:

1. Your group number.

2. A summary of what you (personally) did.

3. A statement of AI tool usage.

4. How you would rate the contributions of you and your partners.  Use the following scoring:

* 3 major contribution

* 2 standard contribution

* 1 minor contribution

* 0 no or negligible contribution

* -1 major hindrance

**Note, contribution is a measure of results but not necessarily the time spent. I will interview your group if there are wildly varying peer assessments.**

All submissions are through Learn.
Please submit the report and peer assessment as PDF files.


Assessment (provisional)
------------------------

The following categories are assessed (note, part A requires more work
than parts B and C):

1. Part A sensor models
1. Part A motion model
1. Part A EKF details
1. Part A results
1. Part A discussion
1. Part B sensor models
1. Part B motion models
1. Part B implementation
1. Part B results
1. Part B discussion
1. Part C sensor model
1. Part C occupancy grid implementation
1. Part C occupancy grid
1. Part C Turtlebot map
1. Part C discussion

In addition, marks are allocated for:

1. Report presentation
1. Report writing

A well-written report detailing exactly how you performed each stage of the assignment (using equations, diagrams, and graphs where appropriate) but got poor results will get a better mark than a thrown-together report with perfect results.

The word count will be determined using:

``pdftotext report.pdf - | wc -w``
