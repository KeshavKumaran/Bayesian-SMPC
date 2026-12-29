"""Analytic references and footprint-adjusted convex prediction corridors."""
import numpy as np

RADIUS = 5.0
CENTER = np.array([0.0, RADIUS])
HALF_WIDTH = 0.520
ROBOT_RADIUS = 0.25
SPEED = 0.6
WEDGE = 0.11  # radians on each side of the reference radial line


def clearance(scenario, x):
    """Signed disc-to-wall clearance in metres at a sampled state."""
    if scenario == "straight":
        offset = x[1]
    elif scenario == "curved":
        offset = np.linalg.norm(x[:2] - CENTER) - RADIUS
    else:
        raise ValueError(f"Unknown scenario {scenario!r}")
    return HALF_WIDTH - ROBOT_RADIUS - abs(offset)


def window(scenario, k, horizon, dt):
    """Return Euler-feasible reference and absolute-state inequalities N x <= b."""
    time = (k + np.arange(horizon + 1)) * dt
    states = np.zeros((horizon + 1, 5))
    inputs = np.zeros((horizon, 2))
    normals = np.zeros((horizon, 4, 5))
    usable = HALF_WIDTH - ROBOT_RADIUS
    if scenario == "straight":
        states[:, 0] = SPEED * time
        states[:, 3] = SPEED
        normals[:, :, 1] = [1, -1, 1, -1]
        return states, inputs, normals, np.full((horizon, 4), usable)
    if scenario != "curved":
        raise ValueError(f"Unknown scenario {scenario!r}")
    rate = SPEED / RADIUS
    angle = rate * time
    radial = np.column_stack((np.sin(angle), -np.cos(angle)))
    states[:, :2] = CENTER + RADIUS * radial
    # The chord from sample i to i+1 points along its midpoint tangent.
    states[:, 2] = angle + rate * dt / 2
    states[:, 3] = SPEED * np.sinc(rate * dt / (2 * np.pi))
    states[:, 4] = rate
    outward = radial[1:]
    tangent = np.column_stack((-outward[:, 1], outward[:, 0]))
    slope = np.tan(WEDGE)
    normals[:, 0, :2] = -outward
    normals[:, 1, :2] = outward
    normals[:, 2, :2] = tangent - slope * outward
    normals[:, 3, :2] = -tangent - slope * outward
    bounds = normals[:, :, :2] @ CENTER
    bounds[:, 0] -= RADIUS - usable
    bounds[:, 1] += (RADIUS + usable) * np.cos(WEDGE)
    return states, inputs, normals, bounds

