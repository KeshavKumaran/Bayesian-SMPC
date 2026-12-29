# Independent controller review

## Derivation and interfaces

With t=dt, h=heading and s=speed, Euler integration gives position increment t s (cos h,sin h). The heading and speed columns of its position Jacobian are t s (-sin h,cos h) and t(cos h,sin h). The heading update adds t times yaw rate. The acceleration input block is t I in the final two rows. Choosing c=f_d(r,u_r)-Ar-Bu_r reproduces the operating point exactly. src/mpc.py linearise implements these derivatives. A single 2π shift selects a consistent branch for the entire continuous reference window.

For reference errors e, stage cost is eᵀQe + uᵀRu + (u-u_prev)ᵀD(u-u_prev); terminal cost is 3eᵀQe. The first rate uses the applied previous input. Conditional expected state cost adds tr(QP), fixed during each optimisation. Expanding squares removes constants without changing minimisers. Independent dynamic programming on augmented state [e,u_prev] gives the unconstrained finite-horizon oracle in tests/test_control.py. Positive definite R implies a unique feasible optimal control sequence for these convex problems.

In src/condensed.py, forward substitution x_i=b_i+M_i z gives quadratic state term zᵀ M_iᵀQ M_i z and linear coefficient 2 M_iᵀQ(b_i-r_i), with terminal 3Q. First differences of stacked z generate input-rate cost including the previous action. Substitution in each future physical and tightened corridor inequality reproduces the direct QP. The omitted initial state cost is constant.

Conditionally independent sensors multiply the prior by both likelihoods before normalisation. The disturbance for this step uses that posterior. Future beliefs use (Tᵀ)^i b, yielding the second moment sum_s b_i(s) W_s because all conditional means vanish. For unequal times the conditional cross moment vanishes given the entire terrain path, and hence after marginalising. This justifies the stated covariance recursion for fixed linearisation and open-loop inputs. P_0=0 assumes exact current state observation. The quantile margin applies separately to each future direction and is approximate for the terrain mixture. These properties match src/bayesian.py Forecast.update and src/mpc.py MPC.solve.

## Findings and corrections

| Severity | Former behaviour | Change and regression evidence |
|---|---|---|
| Major | CVXPY accepted finite candidates on optimal_inaccurate without a physical/dynamics residual check. | MPC.solve now gates both solvers on finite state and action and maximum absolute primal violation ≤1e-4 in native units. A mocked inaccurate trajectory with illegal actions now activates bounded braking. The residual_failure status retains solver classification. |
| Major | SciPy's single local failure status conflated solver failure with a genuinely infeasible QP. | On SLSQP failure, src/condensed.py sends the same linear constraints and bounds to HiGHS for feasibility classification. Both backends correctly classify a corridor violation which is uncontrollable at the first Euler step. |
| Major | Current CVXPY classified the previous parameterised objective as non-DPP, rebuilding the problem on repeated steps. At 1e-5 relative/absolute tolerances the expanded objective yielded max trajectory disagreement 1.40e-3, and the LQ oracle revealed a max control error of 1.42e-3. | Expanded reference and previous-input squares and dropped decision-independent constants for DPP caching. Tightened both OSQP tolerances to 1e-8. Kept common weights and all limits. Backend names can now be pinned. |
| Minor | Controller log lacked separate optimisation timing. | Timed the CVXPY solve call including its canonicalisation and SciPy minimize call including any failure diagnosis. Full computation timing is handled by simulation. These wall-clock measurements depend on hardware and first-call setup. |

No critical mathematical defect was found in the filter, covariance recursion or QP structure. At the input and state hard limits, prediction residual acceptance allows up to 1e-4 error and the issued action is clipped. Bounded braking handles failure without a safety or stopping-distance guarantee.

## Numerical checks

The 11 cases in tests/test_control.py passed under unittest discovery with both backends. The suite covers enumerated hidden-state paths, contradictory and extreme/flat evidence, stationary convergence, pgmpy/NumPy agreement, analytic saturated H=1 solution, augmented-state Riccati control, lifted covariance, active and zero tightening, 4π heading shifts, solver failures and infeasible bounded braking. The separate environment suite checks the plant derivatives.

For the feasible H=10 curved case in test_backend_comparison_and_heading_periodicity, the condensed cost Hessian eigenvalues ranged from 0.298 to 6.045 (condition number 20.29). With three decimals in the test perturbations, the results were:

| Backend | Full tracking/effort/rate cost | First acceleration and angular acceleration | Max primal residual | Cold optimisation wall time |
|---|---:|---|---:|---:|
| SciPy SLSQP | 0.75355400954 | (0.09633412, -0.33201638) | 4.44e-16 | 2.11 ms |
| CVXPY/OSQP | 0.75355400649 | (0.09632300, -0.33202195) | 5.12e-11 | 202.53 ms |

Maximum absolute trajectory difference was 3.57e-6 over all states. Acceptance tolerances are 2e-4 for first control and trajectory components and 1e-6 for independent full objective cost. For the deliberately infeasible H=4 straight case with y=3 m and yaw rate -0.5 rad/s, both classified infeasible and returned [-1,3]. Measured solver times were 7.88 ms (SciPy, including feasibility LP) and 89.68 ms (CVXPY/OSQP). No feasible optimum or optimal cost exists in that case. Timing is descriptive for these single executions. These checks support choosing OSQP for the locked evaluation backend.
