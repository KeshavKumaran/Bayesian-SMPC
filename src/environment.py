"""Synthetic Markov terrain, binary sensor evidence and conditional plant noise."""
import numpy as np

from .dynamics import noise_matrix, step

T = np.array([[0.96, 0.04], [0.10, 0.90]])
PRIOR = np.array([T[1, 0], T[0, 1]]) / (T[1, 0] + T[0, 1])
SIGMAS = np.array([np.diag(np.square(std)) for std in [(0.10, 0.18), (0.42, 0.75)]])
# Rows within each sensor table index normal/slippery. Columns index binary reports.
CPT = np.array([[[0.90, 0.10], [0.20, 0.80]],
                [[0.85, 0.15], [0.25, 0.75]]])


class Environment:
    def __init__(self, seed, cpt=None):
        self.cpt = CPT if cpt is None else np.asarray(cpt, dtype=float)
        if (self.cpt.shape != (2, 2, 2) or np.any(self.cpt < 0)
                or not np.allclose(self.cpt.sum(axis=2), 1, rtol=0, atol=1e-10)):
            raise ValueError("sensor likelihood rows must be probability vectors")
        self.rng = np.random.default_rng(seed)
        self.regime = int(self.rng.choice(2, p=PRIOR))
        self.evidence = self._draw_evidence()

    def _draw_evidence(self):
        return tuple(int(self.rng.choice(2, p=table[self.regime])) for table in self.cpt)

    def observe(self):
        return self.evidence

    def advance(self, x, u, dt):
        error = self.rng.multivariate_normal(np.zeros(2), SIGMAS[self.regime])
        next_x = step(x, u, dt) + noise_matrix(x, dt) @ error
        self.regime = int(self.rng.choice(2, p=T[self.regime]))
        self.evidence = self._draw_evidence()
        return next_x
