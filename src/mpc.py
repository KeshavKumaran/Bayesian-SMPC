"""Reference-linearised open-loop stochastic MPC with corridor tightening."""
from time import perf_counter

try:
    import cvxpy as cp
    import osqp
except ImportError:
    cp = None
import numpy as np
from scipy.stats import norm

from .dynamics import noise_matrix, step


def linearise(x, u, dt):
    heading, speed = x[2:4]
    cs, sn = np.cos(heading), np.sin(heading)
    A = np.eye(5)
    A[0, 2:4] = [-dt * speed * sn, dt * cs]
    A[1, 2:4] = [dt * speed * cs, dt * sn]
    A[2, 4] = dt
    B = np.zeros((5, 2))
    B[3:] = dt * np.eye(2)
    return A, B, step(x, u, dt) - A @ x - B @ u


class MPC:
    def __init__(self, H, dt, epsilon, faces, backend="auto"):
        if H < 1 or dt <= 0 or not 0 < epsilon < 0.5:
            raise ValueError("require positive horizon and dt, and epsilon in (0,0.5)")
        self.H, self.dt = H, dt
        self.quantile = norm.ppf(1 - epsilon)
        self.limits = np.array([1., 3.])
        Q = np.diag([12., 12., 4., 2., 1.])
        R = np.diag([0.15, 0.08])
        D = np.diag([0.25, 0.12])
        self.weights = Q, R, D
        if backend not in ("auto", "scipy", "osqp"):
            raise ValueError("backend must be auto, scipy or osqp")
        if backend == "auto":
            backend = "osqp" if cp is not None else "scipy"
        self.backend = backend
        if backend == "scipy":
            return
        if cp is None:
            raise RuntimeError("osqp backend requires CVXPY and OSQP")
        self.x = cp.Variable((H + 1, 5))
        self.u = cp.Variable((H, 2))
        self.x0, self.prev = cp.Parameter(5), cp.Parameter(2)
        self.ref = cp.Parameter((H + 1, 5))
        self.A = [cp.Parameter((5, 5)) for _ in range(H)]
        self.c = cp.Parameter((H, 5))
        self.n = [cp.Parameter((faces, 5)) for _ in range(H)]
        self.d = cp.Parameter((H, faces))
        constraints = [self.x[0] == self.x0]
        objective = 0
        B = np.vstack((np.zeros((3, 2)), dt * np.eye(2)))
        for i in range(H):
            future = self.x[i + 1]
            previous = self.prev if i == 0 else self.u[i - 1]
            # Drop reference-only constants to keep CVXPY parameterisation DPP.
            objective += cp.quad_form(self.x[i], Q) - 2 * (Q @ self.ref[i]) @ self.x[i]
            objective += cp.quad_form(self.u[i], R)
            if i == 0:
                objective += cp.quad_form(self.u[i], D) - 2 * (D @ previous) @ self.u[i]
            else:
                objective += cp.quad_form(self.u[i] - previous, D)
            constraints += [future == self.A[i] @ self.x[i] + B @ self.u[i] + self.c[i],
                            self.n[i] @ future <= self.d[i],
                            future[3] >= 0, future[3] <= 1, cp.abs(future[4]) <= 2,
                            cp.abs(self.u[i]) <= self.limits]
        objective += cp.quad_form(self.x[-1], 3 * Q) - 6 * (Q @ self.ref[-1]) @ self.x[-1]
        self.problem = cp.Problem(cp.Minimize(objective), constraints)

    def solve(self, x, prev_u, xref, uref, normals, bounds, noise_cov):
        H = self.H
        ref = xref.copy()
        ref[:, 2] += 2 * np.pi * np.round((x[2] - ref[0, 2]) / (2 * np.pi))
        matrices = []
        covariance = np.zeros((H + 1, 5, 5))
        margins = np.zeros_like(bounds, dtype=float)
        offsets = np.empty((H, 5))
        for i in range(H):
            A, B, offsets[i] = linearise(ref[i], uref[i], self.dt)
            G = noise_matrix(ref[i], self.dt)
            covariance[i+1] = A @ covariance[i] @ A.T + G @ noise_cov[i] @ G.T
            variances = np.sum((normals[i] @ covariance[i+1]) * normals[i], axis=1)
            margins[i] = self.quantile * np.sqrt(np.maximum(0., variances))
            matrices.append(A)
        tightened = bounds - margins
        if self.backend == "scipy":
            from .condensed import solve
            status, plan, prediction, seconds = solve(
                x, prev_u, ref, matrices, B, offsets, normals, tightened,
                *self.weights, self.limits)
        else:
            self.x0.value, self.prev.value, self.ref.value = x, prev_u, ref
            for i in range(H):
                self.A[i].value, self.n[i].value = matrices[i], normals[i]
            self.c.value, self.d.value = offsets, tightened
            start = perf_counter()
            try:
                self.problem.solve(solver=cp.OSQP, warm_start=True, eps_abs=1e-8,
                                   eps_rel=1e-8, max_iter=10000, verbose=False)
                status = self.problem.status
            except cp.error.SolverError:
                status = "solver_error"
            seconds = perf_counter() - start
            plan, prediction = None, None
            if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                plan, prediction = self.u.value, self.x.value
        residual = np.nan
        if plan is not None and prediction is not None:
            residual = max_residual(x, plan, prediction, matrices, B, offsets,
                                    normals, tightened, self.limits)
            if not np.isfinite(residual) or residual > 1e-4:
                status = f"residual_failure ({status})"
                plan = None
        fallback = plan is None
        if fallback:
            # Roll out the same bounded braking law for logging.
            prediction = np.empty((H + 1, 5))
            prediction[0] = x
            for i in range(H):
                brake = np.clip(-prediction[i, 3:] / self.dt, -self.limits, self.limits)
                prediction[i+1] = step(prediction[i], brake, self.dt)
                if i == 0:
                    action = brake
        else:
            action = np.clip(plan[0], -self.limits, self.limits)
            prediction = prediction.copy()
        return dict(u=action, prediction=prediction, covariance=covariance, margins=margins,
                    status=status, fallback=bool(fallback), backend=self.backend,
                    optimization_seconds=seconds, max_residual=residual)


def max_residual(x, plan, prediction, matrices, B, offsets, faces, tightened, limits):
    """Largest raw primal violation in the model's native SI units."""
    if not (np.isfinite(plan).all() and np.isfinite(prediction).all()):
        return np.inf
    future = prediction[1:]
    affine = np.einsum("kij,kj->ki", matrices, prediction[:-1]) + plan @ B.T + offsets
    return float(max(np.max(np.abs(x - prediction[0])), np.max(np.abs(future-affine)),
                     np.max(np.abs(plan)-limits), np.max(-future[:,3]),
                     np.max(future[:,3]-1), np.max(np.abs(future[:,4])-2),
                     np.max(np.einsum("kfj,kj->kf", faces, future)-tightened)))

