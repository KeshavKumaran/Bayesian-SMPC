# Plant and prediction

dynamics.step integrates the stated unicycle derivatives with forward Euler. The state uses metres, radians and seconds. The disturbance is a held linear and angular acceleration error. dynamics.noise_matrix has bottom block dt I and three zero rows. environment.advance adds G w after the nominal step. No velocity clipping hides physical limit violations. The simulated state is fully observed. Heading is continuous across revolutions. MPC.solve selects the equivalent reference heading closest to the measured initial heading and shifts the whole window together.

references.window returns constant-speed straight motion or circular samples about (0,5) m. Chord speed and chord heading make the curved samples feasible for the Euler map. The footprint shrinks the usable half-width from 0.520 to 0.270 m. The straight corridor repeats its lateral inequalities to maintain four faces. For the bend, two wedge rays bound angular deviation to 0.11 rad. An inner tangent excludes the inner disk and an outer chord inside the outer circle bounds radial reach throughout the wedge. references.clearance uses the physical strip or annulus independent of these prediction faces.

# Evidence and forecasting

The stationary distribution of the row-stochastic T initializes terrain and belief. Given terrain s, the two binary sensors and the disturbance are independent. Environment.observe returns the evidence for the disturbance about to be applied. Environment.advance draws that disturbance, advances the regime and generates the next evidence. The simulation seed controls all environmental draws and each transition consumes the same sequence of draws across controllers.

Forecast.update multiplies prior(s) by both observed conditional probabilities and normalizes. With this posterior b, horizon index i uses belief (Tᵀ)^i b, starting at i=0, and disturbance covariance W_i = sum_s belief_i(s) Sigma_s. The next update's prior is Tᵀ b. Fixed SMPC uses the stationary mixture. Deterministic MPC sets W_i=0. Tables and acceleration standard deviations in environment.py are synthetic.

# Linearisation, expected cost and constraints

mpc.linearise differentiates the Euler map at each reference state and input. A equals I plus dt times the continuous state Jacobian. Its nonzero derivative terms arise from v cos(theta), v sin(theta) and omega. B has lower block dt I. The affine correction is c=f_d(ref,u_ref)-A ref-B u_ref. The predicted mean follows mu_next=A mu+B u+c.

MPC.solve starts P_0=0 and computes P_next=A P Aᵀ+G W Gᵀ. Conditional zero means and independent draws given the regime sequence imply zero cross-time disturbance covariance even though terrain persistence couples disturbance magnitudes. This recursion describes the frozen linear model with future open-loop inputs. The nonlinear plant and future replanning may produce different errors.

MPC minimizes the sum of squared mean tracking errors weighted by Q, input effort weighted by R, and changes from the previous input weighted by D. Terminal weight is 3Q. Diagonals are Q=(12,12,4,2,1), R=(0.15,0.08), D=(0.25,0.12). Expected quadratic tracking cost adds trace(Q P_i) and a terminal trace, constant in the decisions because Jacobians are frozen along the reference. Both solvers omit these constants.

At each future step impose predicted mean speed in [0,1], mean yaw rate within ±2, and input bounds ±(1,3). For each footprint-adjusted face nᵀx ≤ d impose nᵀmu ≤ d - Φ⁻¹(1-ε) sqrt(nᵀP n). ε is an individual face tolerance. Moment matching preserves covariance while the predictive mixture generally has non-Gaussian tails. Joint, whole-episode and exact individual safety guarantees remain unestablished. Solver failure invokes bounded braking toward zero speed and yaw rate; safety during braking remains unverified.

The direct QP expands reference and first-input-rate squares for parameter caching, dropping decision-independent constants. The condensed implementation eliminates intermediate states. Both screen candidate trajectories against the primal equalities and inequalities at tolerance 1e-4 in native units. See control_review.md for numerical equivalence evidence.
