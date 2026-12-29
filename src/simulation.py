from collections import defaultdict
from time import perf_counter
import numpy as np
from .environment import CPT, Environment
from .references import window, clearance
from .bayesian import Forecast
from .mpc import MPC


def simulate(controller, scenario, steps, horizon, dt, epsilon, seed, backend="auto", sensor_quality=1.0):
    if steps < 1:
        raise ValueError("steps must be positive")
    if not 0 <= sensor_quality <= 1:
        raise ValueError("sensor_quality must be between zero and one")
    cpt = .5 + sensor_quality * (CPT - .5)
    env, forecast = Environment(seed, cpt), Forecast(controller, cpt)
    reference, _, faces, _ = window(scenario, 0, horizon, dt)
    engine = MPC(horizon, dt, epsilon, faces.shape[1], backend=backend)
    x, previous = reference[0].copy(), np.zeros(2)
    states, references = [x], [reference[0]]
    clearances = [clearance(scenario, x)]
    records = defaultdict(list)
    for k in range(steps):
        reference, controls, faces, bounds = window(scenario, k, horizon, dt)
        evidence = env.observe()
        start = perf_counter()
        posterior, noise = forecast.update(evidence, horizon)
        result = engine.solve(x, previous, reference, controls, faces, bounds, noise)
        result.update(compute_seconds=perf_counter()-start, regime=env.regime,
                      evidence=evidence, posterior=posterior, noise_covariance=noise)
        previous = result["u"]
        x = env.advance(x, previous, dt)
        states.append(x)
        references.append(reference[1])
        clearances.append(clearance(scenario, x))
        for key, value in result.items():
            records[key].append(value)
    states, clearances = np.asarray(states), np.asarray(clearances)
    records.update(state=states, reference=references, clearance=clearances,
                   minimum_clearance=clearances.min(), wall_violation=clearances < 0,
                   speed_violation=(states[:,3]<0) | (states[:,3]>1),
                   yaw_rate_violation=np.abs(states[:,4])>2,
                   time=np.arange(steps+1)*dt, controller=controller, scenario=scenario,
                   horizon=horizon, dt=dt, epsilon=epsilon, seed=seed, sensor_quality=sensor_quality)
    return {key: np.asarray(value) for key, value in records.items()}
