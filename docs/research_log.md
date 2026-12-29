# Implementation log

Two implementation agents owned the plant/environment/reference modules and the inference/control modules respectively. The lead integrated the receding-horizon loop, archive format, visualization and command-line interface. Default dt=0.1 s, horizon=20 and all proposed physical limits were retained.

Used a project venv inheriting installed scientific packages. Package installation encountered WinError 10013 on index access. The compact SciPy condensed solver eliminates states by forward substitution and applies the same cost and affine inequalities. pgmpy factors have a direct NumPy table equivalent. Verify the preferred CVXPY/OSQP and pgmpy paths on a dependency-complete installation.

Only sampled states are checked for physical violations. Terrain switches are random and short runs may stay in one regime. Parameters are provisional. Next verification tasks include finite-difference Jacobian checks, discrete reference residuals, independent geometry and timing checks, solver equivalence and infeasibility cases. Distributional coverage, tuning, stability and comparative performance remain open.

## Stage 2

The installed preferred stack became available and passed direct solver/filter tests. The independent reviews and lead stochastic/development checks supersede the outstanding Stage 1 checks above. See verification.md for severity, numerical evidence and calibration history. Full-controller timings now include inference. The 20 s development setting, shared geometry and OSQP backend are frozen for the held-out protocol. Development seeds were reused across the two targeted geometry settings. An additional narrow-width run separated the revised OSQP tolerance from the geometry adjustment. Results directories dev_stage2 and dev_frozen are intermediate calibration data; development contains the final configuration.
