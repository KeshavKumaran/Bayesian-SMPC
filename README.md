# Bayesian-assisted stochastic MPC for mobile robot navigation

This project aims to find out whether a mobile robot can follow a path more accurately when it has an estimate of how slippery the ground is. In a Python simulation, the robot follows straight and curved corridors while the terrain switches between normal and slippery conditions.

The project compares three model predictive controllers. Each looks two seconds ahead to decide how much to accelerate and turn. The deterministic controller plans around the robot’s expected motion. The fixed stochastic controller leaves a margin for disturbances based on average terrain conditions. The Bayesian controller adjusts that margin using noisy readings about the terrain and the robot’s traction.

## Results

Each controller faced the same 20 terrain and disturbance sequences on each route. The robot reached the goal in all 120 runs. Its footprint stayed within the corridor at every recorded position.

On the curved route, the Bayesian controller reduced the average position tracking error (RMSE) from **17.00 mm to 16.76 mm** compared with the fixed stochastic controller. On the straight route, both averaged about **19.5 mm**. Making the sensor readings less reliable reduced the improvement on the curve. When the readings gave no information about the terrain, the Bayesian controller’s average error returned to the fixed controller’s level.

The animations show the Bayesian controller following each route in a 20-second development run (seed 17). The blue trail shows the robot?s path.

| Straight corridor | Curved corridor |
| --- | --- |
| ![Robot following the straight corridor](docs/animations/straight.gif) | ![Robot following the curved corridor](docs/animations/curved.gif) |

## Further work

A next step is to examine the turns where a change in the terrain estimate led to a different steering command. This could help explain why the sensor readings made more difference on the curved route. Traction measurements from real floor surfaces could also help test whether the small improvement seen in simulation holds up under more realistic conditions.
