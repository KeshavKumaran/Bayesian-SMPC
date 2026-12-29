# Bayesian-assisted stochastic MPC for mobile robot navigation
## Research question and result
Does forecasting terrain-dependent disturbance covariance improve closed-loop tracking or safety relative to stationary statistics? On the held-out curved route, Bayesian SMPC reduced mean per-episode position RMSE by 0.241 mm relative to fixed SMPC (about 1.42%). The straight-route difference was 0.007 mm. All three controllers completed every main episode without sampled wall penetration or braking fallback. These data support a small scenario-dependent tracking effect. They do not establish improved safety or general superiority.

## Model and design
The simulation uses a full-state-feedback acceleration-controlled differential-drive unicycle, forward Euler nonlinear plant, 0.1 s samples, 20-step prediction and 200 control steps per episode (20 s). State is (x, y, heading, forward speed, yaw rate); inputs are linear and angular acceleration. Robot radius 0.25 m, speed 0?1 m/s, absolute yaw rate ?2 rad/s and acceleration limits 1 m/s? and 3 rad/s?. Reference speed 0.6 m/s. Straight strip and 5 m-radius curved annulus have physical half-width 0.520 m and reference centre clearance 0.270 m. Curved local convex wedge half-angle is 0.11 rad.

All controllers share the reference-linearised affine prediction model, objective, physical limits, solver and bounded braking fallback. Q diagonal (12,12,4,2,1), terminal 3Q, input effort weights (0.15,0.08), input-change weights (0.25,0.12). Deterministic MPC sets forecast uncertainty to zero. Fixed SMPC uses the true stationary terrain mixture. Bayesian SMPC updates a two-state belief with current terrain classification and slip evidence and forecasts future probabilities with the Markov transition matrix. Conditional acceleration disturbances have zero mean and independent innovations given terrain. Linear/angular disturbance SDs are (0.10,0.18) on normal terrain and (0.42,0.75) on slippery terrain in m/s? and rad/s?. Transition rows normal/slippery are (0.96,0.04) and (0.10,0.90); stationary slippery probability 2/7. Positive classifier likelihoods are 0.10 and 0.80, and positive slip likelihoods 0.15 and 0.75, conditional on normal/slippery respectively. Sensors are conditionally independent. Current evidence describes the disturbance on the upcoming transition. The controller never observes the hidden terrain.

The covariance recursion starts at zero for the measured state and uses open-loop future inputs and frozen Jacobians. Corridor faces use Gaussian moment-matched margins with individual risk 0.05. Covariance-dependent expected-cost terms are constant in the decision variables. The predictive disturbance mixture generally has non-Gaussian tails.

## Verification and calibration
Two implementation agents built the plant and control modules; two fresh verification agents independently reviewed them. All 21 automated tests passed using unittest discovery (pytest unavailable). Verified CVXPY 1.10.0/OSQP 1.1.3, SciPy condensed optimisation, pgmpy 1.1.2 and NumPy inference. A representative curved QP showed objective disagreement about 3.1e-9 and maximum predicted-state component disagreement below 3.6e-6. Both solvers identified the deliberately infeasible test. Fixes covered primal residual screening, SciPy feasibility diagnosis, parameter caching and controller timing. OSQP with absolute and relative tolerances 1e-8 was frozen for evaluation.

Monte Carlo: 100,000 independent paths per initial slippery belief (0.05, 2/7, 0.85); horizons 1,5,10,20. Maximum relative full-covariance error 1.292%. At nominal 5% individual risk, empirical tails ranged from 2.682% (Wilson 95% interval 2.584?2.784%) to 5.462% (5.323?5.605%). Both extremes concerned one-step speed. These are fixed linear-model projections, distinct from closed-loop wall collisions.

The original physical half-width was 1 m. A 0.485 m calibration exposed prolonged curved-route braking and loss of progress; the frozen width was 0.520 m for all controllers. Final development used seeds 17,29,43: 18/18 completed, position RMSE 0.0167?0.0238 m, minimum clearance 0.2123?0.2413 m, no sampled wall or velocity violations or fallback. Curved Bayesian predictions reached a tightened face on 33/600 development solves. No other development group did. These counts describe development only.

## Held-out experiments (completed)
Main: 3 controllers ? 2 scenarios ? 20 paired seeds = 120 episodes. Sensitivity: 240 further episodes at two degraded sensor levels using the same held-out seeds. All 360 produced result archives. Straight seeds 8100?8119, curved 8200?8219. Matched seeds share exogenous terrain and disturbance sequences across controllers. The number of independent seed blocks per scenario is 20. Completion requires the full record, entering a 0.15 m final-goal disk, and at least 95% signed along-route progress. RMSE is computed per episode and averaged across seeds. Bootstrap intervals use 5,000 within-scenario paired-seed resamples; they are pointwise and descriptive.

## Main results
Per-group means across 20 episodes. Clearance is the mean of each episode's minimum; p95 timing is the mean of each episode's 95th percentile. Main and sensitivity jobs overlapped on the same computer, limiting timing comparisons.

|Scenario|Controller|Position RMSE (mm)|Heading RMSE (rad)|Max tracking error (mm)|Minimum clearance (m)|Completion time (s)|Full controller p95 (ms)|
|---|---|---:|---:|---:|---:|---:|---:|
|straight|deterministic|19.527|0.0243|52.72|0.2355|19.795|10.49|
|straight|fixed|19.527|0.0243|52.72|0.2355|19.795|10.59|
|straight|bayesian|19.520|0.0243|52.69|0.2355|19.795|11.50|
|curved|deterministic|16.999|0.0198|43.06|0.2398|19.805|84.50|
|curved|fixed|16.999|0.0198|43.06|0.2398|19.805|92.66|
|curved|bayesian|16.758|0.0196|42.82|0.2408|19.805|96.86|

Fixed minus Bayesian position RMSE in mm (positive favours Bayesian): curved +0.241 [0.121, 0.382]; straight +0.007 [approximately 0, 0.021]. The straight interval includes zero at numerical precision. Deterministic and fixed mean tracking errors were effectively identical in these scenarios.

## Sensor sensitivity
Both the simulator and the filter used the same reliability table C(q)=0.5+q(C_original?0.5). Main q=1; q=0.5 moves each likelihood halfway toward 0.5; q=0 gives uninformative evidence. Change below is degraded minus original Bayesian position RMSE, in mm. Positive values indicate worse tracking.

|Scenario|q|Mean change (mm)|Paired 95% interval (mm)|
|---|---:|---:|---:|
|curved|0.0|0.241|[0.121, 0.376]|
|curved|0.5|0.186|[0.099, 0.281]|
|straight|0.0|0.007|[-0.000, 0.021]|
|straight|0.5|0.004|[-0.000, 0.012]|

## Scope and interpretation
All parameters and sensors are synthetic. A small curved-route tracking improvement diminished as sensor reliability fell. All main episodes reached the goal and recorded zero wall penetrations, infeasible solves and fallback activations. Zero observed events cannot establish a difference in safety. Clearance is checked only at discrete sample times. Stability, recursive feasibility, real-robot performance and exact chance-constraint satisfaction remain unverified. No energy model, hardware, ROS or learning system was tested.

## Data guide for the receiving analyst
The companion ZIP contains per-episode metrics, per-group means, paired controller differences, sensor contrasts, the frozen configuration, protocol, verification evidence and Monte Carlo estimates. CSV values use native units (position errors in metres); this handoff converts tracking results to millimetres. In paired.csv the sign is controller A minus B. For sensor_pairs.csv it is degraded minus original. Historical verification notes predate the held-out runs; the completed batch records supersede their pending status. For a report, present absolute effects and intervals, compare Bayesian against fixed first, and distinguish development observations from held-out endpoints.