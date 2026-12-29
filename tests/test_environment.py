"""Independent plant and environmental regression tests; discoverable by pytest."""
from itertools import combinations
import unittest

import numpy as np
from numpy.testing import assert_allclose

from src.dynamics import noise_matrix, step
from src.environment import CPT, PRIOR, SIGMAS, T, Environment
from src.mpc import linearise
from src.references import CENTER, HALF_WIDTH, RADIUS, ROBOT_RADIUS, clearance, window


class TestPlant(unittest.TestCase):
    def test_jacobians_and_local_affine_error(self):
        u = np.array([-.42, .18])
        for heading in (-3.14, .82, 7.92):
            x = np.array([1.1, -.3, heading, .65, -.29])
            dt, h = .1, 1e-5
            A, B, c = linearise(x, u, dt)
            Ad = np.column_stack([(step(x+h*d,u,dt)-step(x-h*d,u,dt))/(2*h)
                                  for d in np.eye(5)])
            Bd = np.column_stack([(step(x,u+h*d,dt)-step(x,u-h*d,dt))/(2*h)
                                  for d in np.eye(2)])
            assert_allclose(A, Ad, atol=1e-9)
            assert_allclose(B, Bd, atol=1e-9)
            assert_allclose(A@x+B@u+c, step(x,u,dt), atol=1e-12)
            errors = []
            for size in [.02, .01]:
                dx = x + size*np.array([.3,.2,.8,.7,.1])
                du = u + size*np.array([-.5,.6])
                errors.append(np.linalg.norm(A@dx+B@du+c-step(dx,du,dt)))
            self.assertTrue(.24 < errors[1]/errors[0] < .26)

    def test_motion_and_units(self):
        dt = .1
        x = np.array([0.,0.,np.pi/2,.5,0.])
        assert_allclose(step(x, [.6,-.9], dt), [0,.05,np.pi/2,.56,-.09], atol=1e-15)
        assert_allclose(noise_matrix(x,dt)@[1.,-2.], [0,0,0,.1,-.2])
        # Exact constant-turn solution; Euler global position error halves with dt.
        v, w, duration = .8, .4, 3.
        exact = v/w*np.array([np.sin(w*duration),1-np.cos(w*duration)])
        errors = []
        for dt in [.1,.05]:
            x = [0.,0.,0.,v,w]
            for _ in range(round(duration/dt)):
                x = step(x,[0,0],dt)
            assert_allclose(x[2:], [w*duration,v,w])
            errors.append(np.linalg.norm(x[:2]-exact))
        self.assertTrue(.49 < errors[1]/errors[0] < .51)

    def test_reference_feasibility(self):
        for scenario in ('straight','curved'):
            for k in (0,199,500):
                x,u,N,b = window(scenario,k,20,.1)
                self.assertEqual(x.shape,(21,5))
                self.assertEqual(u.shape,(20,2))
                predicted = [step(xx,uu,.1) for xx,uu in zip(x,u)]
                assert_allclose(predicted,x[1:],atol=1e-13)
                self.assertTrue(np.all((x[:,3]>0)&(x[:,3]<=1)))
                self.assertTrue(np.all(np.abs(x[:,4])<=2))
                self.assertTrue(np.all(np.abs(u) <= [1.,3.]))
                self.assertTrue(np.all((N@x[1:,:,None]).squeeze(-1) <= b))

    def test_known_footprint_clearances(self):
        for offset in (0, HALF_WIDTH-ROBOT_RADIUS, HALF_WIDTH-.1, -HALF_WIDTH):
            expected = HALF_WIDTH-ROBOT_RADIUS-abs(offset)
            for scenario,position in [('straight',[.1,offset]),
                                      ('curved',CENTER+[RADIUS+offset,0])]:
                self.assertAlmostEqual(clearance(scenario,np.array(position)),expected)

    def test_prediction_faces_fit_walls(self):
        for k in (0,60,280):
            for scenario in ('curved','straight'):
                states,_,N,b = window(scenario,k,1,.1)
                A, rhs = N[0,:,:2], b[0]
                if scenario == 'straight':
                    for y in [-HALF_WIDTH,0,HALF_WIDTH]:
                        self.assertEqual(np.all(A@[123,y]<=rhs), abs(y)<=HALF_WIDTH-ROBOT_RADIUS)
                    continue
                corners = []
                for j,l in combinations(range(len(rhs)),2):
                    inds = [j,l]
                    if abs(np.linalg.det(A[inds]))<1e-10:
                        continue
                    point = np.linalg.solve(A[inds],rhs[inds])
                    if np.all(A@point<=rhs+1e-10):
                        corners.append(point)
                self.assertEqual(len(corners),4)
                # Outer radial maximum occurs at a vertex. Inner tangent gives
                # a lower support bound over the entire convex polygon.
                r = (states[1,:2]-CENTER)/RADIUS
                for p in corners:
                    self.assertLessEqual(np.linalg.norm(p-CENTER),RADIUS+HALF_WIDTH-ROBOT_RADIUS+1e-12)
                    self.assertGreaterEqual((p-CENTER)@r,RADIUS-HALF_WIDTH+ROBOT_RADIUS-1e-12)

    def test_paired_streams_across_actions_and_execution_order(self):
        def run(seed, sign):
            env = Environment(seed)
            x = np.zeros(5)
            records = []
            for i in range(200):
                s,e = env.regime,env.observe()
                if sign < 0:
                    self.assertEqual(env.observe(),e)
                u = sign*np.array([np.cos(i/10),np.sin(i/20)])
                xx = env.advance(x,u,.1)
                w = (xx[3:]-x[3:])/.1-u
                records.append([s,*e,*w])
                x = xx
            return np.asarray(records)
        first = run(307,1)
        unrelated = run(309,1)
        assert_allclose(first,run(307,-1),atol=5e-14)
        assert_allclose(first,run(307,1),rtol=0,atol=0)
        self.assertFalse(np.array_equal(first[:,:3],unrelated[:,:3]))

    def test_sensor_study_preserves_disturbances(self):
        perfect = np.broadcast_to(np.eye(2), CPT.shape)
        standard, changed = Environment(335), Environment(335,cpt=perfect)
        for _ in range(200):
            self.assertEqual(standard.regime,changed.regime)
            self.assertEqual(changed.observe(), (changed.regime,changed.regime))
            args = (np.zeros(5),np.zeros(2),.1)
            assert_allclose(standard.advance(*args),changed.advance(*args),atol=0,rtol=0)

    def test_empirical_markov_sensors_noise(self):
        seed, count, dt = 727, 24000, .1
        env = Environment(seed)
        states, outcomes, noise = [], [], []
        # One RNG path through the actual generator. Recover w externally by
        # resetting the supplied plant state and action to zero on every step.
        for _ in range(count):
            states.append(env.regime)
            outcomes.append(env.observe())
            noise.append(env.advance(np.zeros(5),np.zeros(2),dt)[3:]/dt)
        states.append(env.regime)
        states, outcomes, noise = map(np.asarray,(states,outcomes,noise))
        assert_allclose(T.sum(axis=1),1)
        assert_allclose(T.T@PRIOR, PRIOR)
        assert_allclose(PRIOR.sum(),1)
        assert_allclose(CPT.sum(axis=2),1)
        for s in (0,1):
            selected = states[:-1]==s
            n = selected.sum()
            reports, errors = outcomes[selected],noise[selected]
            observed = np.r_[states[1:][selected].mean(),reports.mean(axis=0),reports.prod(axis=1).mean()]
            expected = np.r_[T[s,1],CPT[:,s,1],CPT[:,s,1].prod()]
            self.assertTrue(np.all(abs(observed-expected) < 5*np.sqrt(expected*(1-expected)/n)+1/n))
            cov = SIGMAS[s]
            self.assertTrue(np.all(abs(errors.mean(axis=0)) < 5*np.sqrt(np.diag(cov)/n)))
            cov_se = np.sqrt((np.outer(np.diag(cov),np.diag(cov))+cov**2)/(n-1))
            self.assertTrue(np.all(abs(np.cov(errors.T)-cov)<5*cov_se))
