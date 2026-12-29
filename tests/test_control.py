"""Independent mathematical oracles for forecasting, quadratic control and failures."""
import builtins
import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag
from scipy.stats import norm

from src.bayesian import Forecast
from src.environment import CPT, PRIOR, SIGMAS, T
from src.mpc import MPC, cp, linearise
from src.references import window

BACKENDS = ["scipy"] + (["osqp"] if cp is not None else [])
Q = np.diag([12., 12., 4., 2., 1.])
R = np.diag([.15, .08])
D = np.diag([.25, .12])
DT = .1


def path_filter(observations):
    """Sum joint probabilities of every hidden sequence for a short sequence."""
    from itertools import product
    mass = np.zeros(2)
    for path in product(range(2), repeat=len(observations)):
        p = PRIOR[path[0]]
        for i, (sensor, slip) in enumerate(observations):
            s = path[i]
            p *= CPT[0, s, sensor] * CPT[1, s, slip]
            if i:
                p *= T[path[i-1], s]
        mass[path[-1]] += p
    return mass / mass.sum()


def inputs_from_prediction(prediction):
    return np.diff(prediction[:, 3:5], axis=0) / DT


def cost(prediction, controls, ref, previous):
    delta = prediction-ref
    rates = np.diff(np.vstack([previous, controls]), axis=0)
    return (np.sum((delta[:-1] @ Q)*delta[:-1]) + delta[-1] @ (3*Q) @ delta[-1]
            + np.sum((controls @ R)*controls) + np.sum((rates @ D)*rates))


class BayesianTests(unittest.TestCase):
    def test_sequential_posterior_by_hidden_path_enumeration(self):
        sensors = [(1, 1), (1, 1), (1, 1), (0, 0), (1, 0), (0, 1)]
        f = Forecast("bayesian")
        for i, evidence in enumerate(sensors):
            posterior, _ = f.update(evidence, 4)
            assert_allclose(posterior, path_filter(sensors[:i+1]), atol=1e-13)
            self.assertTrue(np.all(posterior >= 0))
            self.assertAlmostEqual(posterior.sum(), 1.)

    def test_flat_and_informative_sensors_and_identical_forecasts(self):
        for likelihood in [.5, .999]:
            table = np.tile([[likelihood, 1-likelihood], [1-likelihood, likelihood]], (2,1,1))
            p, cov = Forecast("bayesian", table).update((1,1), 8)
            posterior_odds = PRIOR[1]/PRIOR[0] * (likelihood/(1-likelihood))**2
            self.assertAlmostEqual(p[1], posterior_odds/(1+posterior_odds))
            if likelihood == .5:
                _, fixed = Forecast("fixed").update((0,0), 8)
                assert_allclose(cov, fixed, atol=1e-14)
                for backend in BACKENDS:
                    args = window("curved", 8, 8, DT)
                    x = args[0][0] + [0,.01,0,.01,0]
                    sols = [MPC(8,DT,.05,4,backend).solve(x,np.zeros(2),*args,W)
                            for W in (cov, fixed)]
                    assert_allclose(sols[0]["prediction"], sols[1]["prediction"], atol=1e-6)

    def test_horizon_markov_and_mixture(self):
        p, forecast = Forecast("bayesian").update((1,1), 180)
        stationary = T[0,1]/(T[0,1]+T[1,0])
        eigenvalue = 1-T[0,1]-T[1,0]
        for i in [0,1,3,179]:
            pi = stationary + (p[1]-stationary)*eigenvalue**i
            assert_allclose(forecast[i], (1-pi)*SIGMAS[0]+pi*SIGMAS[1], atol=1e-13)
        _, fixed = Forecast("fixed").update((1,1), 1)
        assert_allclose(forecast[-1], fixed[0], atol=2e-11)

    def test_numpy_and_default_factor_paths(self):
        normal_import = builtins.__import__
        def no_pgmpy(name, *args, **kwargs):
            if name.startswith("pgmpy"):
                raise ImportError("exercise numpy path")
            return normal_import(name,*args,**kwargs)
        with patch("builtins.__import__", side_effect=no_pgmpy):
            p, w = Forecast("bayesian").update((1,0), 20)
        p2, w2 = Forecast("bayesian").update((1,0), 20)
        assert_allclose(p,p2)
        assert_allclose(w,w2)


class ControllerTests(unittest.TestCase):
    def test_one_step_closed_form_and_saturation(self):
        ref, ur, faces, bounds = window("straight", 0, 1, DT)
        for backend in BACKENDS:
            engine = MPC(1,DT,.05,4,backend)
            for yaw_target in [.08, 20.]:
                ref[-1,4] = yaw_target
                x = ref[0].copy()
                x[3] -= .04
                previous = np.array([.1,-.05])
                # Terminal velocity and yaw rate are the only controllable states at H=1.
                gains = np.diag(3*Q)[3:]
                nominal = (DT*gains*(ref[-1,3:]-x[3:])+np.diag(D)*previous)
                nominal /= np.diag(R+D)+DT**2*gains
                expected = np.clip(nominal,[-1,-3],[1,3])
                sol = engine.solve(x,previous,ref,ur,faces,bounds,np.zeros((1,2,2)))
                self.assertFalse(sol["fallback"])
                assert_allclose(sol["u"],expected,atol=3e-5)
                self.assertLess(sol["max_residual"],1e-4)

    def test_unconstrained_lqr_with_previous_input_as_state(self):
        H = 7
        ref, ur, faces, bounds = window("straight", 0, H, DT)
        x = ref[0] + [.02,-.01,.02,-.018,.01]
        previous = np.array([.04,-.02])
        # Exact straight-reference tangent dynamics from the differential equations.
        A = np.eye(5)
        A[0,3],A[1,2],A[2,4] = DT,ref[0,3]*DT,DT
        B = np.zeros((5,2))
        B[3:] = DT*np.eye(2)
        F = block_diag(A,np.zeros((2,2)))
        L = np.vstack([B,np.eye(2)])
        state_cost, P = block_diag(Q,D), block_diag(3*Q,np.zeros((2,2)))
        cross = np.vstack([np.zeros((5,2)), -D])
        gains = []
        for _ in range(H):
            N = F.T @ P @ L + cross
            K = np.linalg.solve(R + D + L.T @ P @ L,N.T)
            gains.append(K)
            P = state_cost + F.T @ P @ F - N @ K
        z = np.r_[x-ref[0],previous]
        value = z @ P @ z
        optimal = []
        for K in reversed(gains):
            u = -K @ z
            optimal.append(u)
            z = F @ z + L @ u
        for backend in BACKENDS:
            zeros = Forecast("deterministic").update((0,0),H)[1]
            sol = MPC(H,DT,.05,4,backend).solve(x,previous,ref,ur,faces,bounds,zeros)
            self.assertFalse(sol["fallback"])
            controls = inputs_from_prediction(sol["prediction"])
            assert_allclose(controls,optimal,atol=2e-4)
            self.assertAlmostEqual(cost(sol["prediction"],controls,ref,previous),value,places=6)
            assert_allclose(sol["margins"],0)
            assert_allclose(sol["covariance"],0)

    def test_covariance_by_independent_impulse_responses(self):
        H = 9
        args = window("curved",35,H,DT)
        ref, ur, faces, _ = args
        W = Forecast("bayesian").update((0,1),H)[1]
        sol = MPC(H,DT,.05,4,"scipy").solve(ref[0],np.zeros(2),*args,W)
        self.assertFalse(sol["fallback"])
        np.testing.assert_array_equal(sol["covariance"][0],0)
        for k in range(1,H+1):
            expected = np.zeros((5,5))
            for j in range(k):
                response = np.vstack([np.zeros((3,2)), DT*np.eye(2)])
                for l in range(j+1,k):
                    A,_,_ = linearise(ref[l],ur[l],DT)
                    response = A @ response
                expected += response @ W[j] @ response.T
            P = sol["covariance"][k]
            assert_allclose(P,expected,atol=1e-13)
            assert_allclose(P,P.T,atol=1e-13)
            self.assertGreaterEqual(np.linalg.eigvalsh(P).min(),-1e-13)
            for j,n in enumerate(faces[k-1]):
                self.assertAlmostEqual(sol["margins"][k-1,j], norm.isf(.05)*np.sqrt(n@expected@n))

    def test_tightened_face_changes_solution(self):
        # A synthetic lateral face at the final step has nonzero uncertainty.
        H=6
        ref,ur,_,_ = window("straight",0,H,DT)
        x=ref[0].copy()
        faces=np.zeros((H,1,5))
        faces[-1,0,0]=1.
        bounds=np.ones((H,1))*5
        bounds[-1,0]=ref[-1,0]+.001
        W=np.tile(np.diag([.01,.02]),(H,1,1))
        for backend in BACKENDS:
            engine = MPC(H,DT,.05,1,backend)
            nominal=engine.solve(x,np.zeros(2),ref,ur,faces,bounds,np.zeros_like(W))
            stochastic=engine.solve(x,np.zeros(2),ref,ur,faces,bounds,W)
            self.assertFalse(stochastic["fallback"])
            self.assertGreater(stochastic["margins"][-1,0],.001)
            self.assertLessEqual(stochastic["prediction"][-1,0],bounds[-1,0]-stochastic["margins"][-1,0]+1e-5)
            self.assertLess(stochastic["u"][0],nominal["u"][0]-.01)

    def test_infeasible_and_bounded_brake(self):
        H=4
        ref,ur,faces,bounds = window("straight",2,H,DT)
        x=ref[0].copy()
        x[1],x[4]=3.,-.5
        for backend in BACKENDS:
            sol=MPC(H,DT,.05,4,backend).solve(x,np.zeros(2),ref,ur,faces,bounds,np.zeros((H,2,2)))
            self.assertIn("infeasible",sol["status"])
            self.assertTrue(sol["fallback"])
            assert_allclose(sol["u"],[-1,3])
            controls=inputs_from_prediction(sol["prediction"])
            self.assertTrue(np.all(abs(controls) <= [1.000001,3.000001]))

    @unittest.skipIf(cp is None,"CVXPY/OSQP unavailable")
    def test_solver_error_and_inaccurate_candidate(self):
        H=2
        args=window("straight",0,H,DT)
        engine=MPC(H,DT,.05,4,"osqp")
        x=args[0][0]
        W=np.zeros((H,2,2))
        with patch.object(engine.problem,"solve", side_effect=cp.error.SolverError()):
            sol=engine.solve(x,np.zeros(2),*args,W)
            self.assertTrue(sol["fallback"])
            self.assertEqual(sol["status"],"solver_error")
        def inaccurate(**kwargs):
            engine.problem._status=cp.OPTIMAL_INACCURATE
            engine.x.value=args[0]
            engine.u.value=np.full((H,2),4.)
        with patch.object(engine.problem,"solve",side_effect=inaccurate):
            sol=engine.solve(x,np.zeros(2),*args,W)
            self.assertTrue(sol["fallback"])
            self.assertGreater(sol["max_residual"],1.)
            self.assertIn("residual_failure",sol["status"])

    @unittest.skipIf(cp is None,"both backends required")
    def test_backend_comparison_and_heading_periodicity(self):
        H=10
        args=window("curved",57,H,DT)
        x=args[0][0]+[.055,-.047,.088,-.054,.06]
        previous=np.array([-.08,.09])
        W=Forecast("fixed").update((1,1),H)[1]
        sols=[MPC(H,DT,.05,4,b).solve(x,previous,*args,W) for b in BACKENDS]
        for sol in sols:
            self.assertFalse(sol["fallback"])
            self.assertLess(sol["max_residual"],1e-4)
        scipy_sol,osqp_sol=sols
        assert_allclose(scipy_sol["u"],osqp_sol["u"],atol=2e-4)
        assert_allclose(scipy_sol["prediction"],osqp_sol["prediction"],atol=2e-4)
        objective=[cost(s["prediction"],inputs_from_prediction(s["prediction"]),args[0],previous) for s in sols]
        self.assertLess(abs(objective[1]-objective[0]),1e-6)
        shifted=x.copy()
        shifted[2]+=4*np.pi
        alt=MPC(H,DT,.05,4,"osqp").solve(shifted,previous,*args,W)
        assert_allclose(alt["u"],osqp_sol["u"],atol=2e-5)
        print("Curved comparison: cost, first input, max residual, solve seconds",
              [(objective[i],s["u"].tolist(),s["max_residual"],s["optimization_seconds"]) for i,s in enumerate(sols)],
              "max trajectory difference",abs(sols[0]["prediction"]-sols[1]["prediction"]).max())
