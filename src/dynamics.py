"""Forward Euler map for an acceleration-controlled unicycle with unwrapped yaw."""
import numpy as np


def step(x, u, dt):
    _, _, heading, speed, yaw_rate = x
    derivative = np.array([speed * np.cos(heading), speed * np.sin(heading),
                           yaw_rate, u[0], u[1]])
    return np.asarray(x) + dt * derivative


def noise_matrix(x, dt):
    """Map held acceleration errors (m/s², rad/s²) to a state increment."""
    matrix = np.zeros((5, 2))
    matrix[3:, :] = dt * np.eye(2)
    return matrix
