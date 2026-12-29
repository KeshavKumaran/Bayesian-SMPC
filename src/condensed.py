"""Dense condensed form of the shared QP for installations without CVXPY/OSQP."""
from time import perf_counter
import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds, linprog


def solve(x, previous, ref, matrices, B, offsets, normals, bounds, Q, R, D, limits):
    H = len(offsets)
    base = [x]
    maps = [np.zeros((5, 2*H))]
    for i, A in enumerate(matrices):
        M = A @ maps[-1]
        M[:, 2*i:2*i+2] += B
        maps.append(M)
        base.append(A @ base[-1] + offsets[i])
    base, maps = np.asarray(base), np.asarray(maps)
    difference = np.eye(2*H) - np.eye(2*H, k=-2)
    rate_cost = np.kron(np.eye(H), D)
    P = np.kron(np.eye(H), R) + difference.T @ rate_cost @ difference
    q = -difference.T @ rate_cost @ np.r_[previous,np.zeros(2*H-2)]
    rows, rhs = [], []
    speed_faces = np.eye(5)[[3,3,4,4]] * np.array([1,-1,1,-1])[:,None]
    for i in range(1,H+1):
        M = maps[i]
        weight = Q if i < H else 3*Q
        P += M.T @ weight @ M
        q += M.T @ weight @ (base[i]-ref[i])
        faces = np.vstack((normals[i-1], speed_faces))
        rows.extend(faces @ M)
        rhs.extend(np.r_[bounds[i-1],1,0,2,2] - faces @ base[i])
    limits = np.tile(limits,H)
    start = perf_counter()
    result = minimize(lambda z: (z @ P @ z + 2*q @ z, 2*(P @ z+q)),
                      np.zeros(2*H), jac=True, method="SLSQP",
                      bounds=Bounds(-limits,limits),
                      constraints=[LinearConstraint(rows,-np.inf,rhs)],
                      options={"ftol":1e-8,"maxiter":200})
    if result.success and np.all(np.asarray(rows) @ result.x <= np.asarray(rhs)+1e-5):
        return "scipy_optimal", result.x.reshape(H, 2), base + maps @ result.x, perf_counter()-start
    # A failed local solve alone is insufficient to classify an infeasible QP.
    feasibility = linprog(np.zeros(2*H), A_ub=rows, b_ub=rhs,
                          bounds=list(zip(-limits, limits)), method="highs")
    status = "infeasible" if feasibility.status == 2 else "scipy_failure: " + result.message
    return status, None, None, perf_counter()-start
