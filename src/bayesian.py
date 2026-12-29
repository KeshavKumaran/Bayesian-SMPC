"""Finite-state terrain filter and open-loop covariance forecast."""
import numpy as np

from .environment import CPT, PRIOR, SIGMAS, T


class Forecast:
    def __init__(self, mode, cpt=None):
        cpt = CPT if cpt is None else np.asarray(cpt)
        if mode not in {"deterministic", "fixed", "bayesian"}:
            raise ValueError("unknown forecasting mode")
        self.mode = mode
        self.prior = np.array(PRIOR, dtype=float)
        if mode == "bayesian":
            # Tabulate the two independent observation likelihoods once.
            try:
                from pgmpy.factors.discrete import DiscreteFactor
            except ImportError:
                self.likelihood = cpt[0][:, :, None] * cpt[1][:, None, :]
                return

            terrain = DiscreteFactor(["terrain", "classification"], [2, 2], cpt[0])
            traction = DiscreteFactor(["terrain", "slip"], [2, 2], cpt[1])
            joint = terrain * traction
            self.likelihood = np.transpose(joint.values, [
                joint.variables.index(name) for name in ("terrain", "classification", "slip")
            ])

    def update(self, evidence, H):
        posterior = np.full(2, np.nan)
        if self.mode == "deterministic":
            return posterior, np.zeros((H, 2, 2))
        belief = np.array(PRIOR, dtype=float)
        if self.mode == "bayesian":
            classification, slip = evidence
            weighted = self.prior * self.likelihood[:, classification, slip]
            posterior = weighted / weighted.sum()
            self.prior = T.T @ posterior
            belief = posterior
        cov = np.empty((H, 2, 2))
        for i in range(H):
            cov[i] = belief[0] * SIGMAS[0] + belief[1] * SIGMAS[1]
            belief = T.T @ belief
        return posterior, cov

