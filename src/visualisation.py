import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
from .references import CENTER, RADIUS, HALF_WIDTH, ROBOT_RADIUS


def geometry(ax, data):
    ref = data["reference"]
    ax.plot(*ref[:, :2].T, "--", color="gray", label="Reference")
    if str(data["scenario"]) == "straight":
        for y in [-HALF_WIDTH, HALF_WIDTH]:
            ax.axhline(y, color="black")
    else:
        for radius in [RADIUS-HALF_WIDTH, RADIUS+HALF_WIDTH]:
            ax.add_patch(Circle(CENTER, radius, fill=False))
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.autoscale_view()


def plot(data, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    route, error, control, belief = axes.flat
    geometry(route, data)
    x, t = data["state"], data["time"]
    route.plot(*x[:, :2].T, label="Robot")
    route.legend()
    error.plot(t, np.linalg.norm((x-data["reference"])[:, :2], axis=1))
    error.set(xlabel="Time (s)", ylabel="Position error (m)")
    control.step(t[:-1], data["u"], where="post", label=["a (m/s²)", "α (rad/s²)"])
    control.set_xlabel("Time (s)")
    control.legend()
    belief.step(t[:-1], data["regime"], where="post", label="True slippery state")
    if np.isfinite(data["posterior"]).any():
        belief.plot(t[:-1], data["posterior"][:, 1], label="Slippery posterior")
    belief.set(xlabel="Time (s)", ylim=(-.05, 1.05))
    belief.legend()
    fig.savefig(path)
    plt.close(fig)


def animate(data, path):
    fig, ax = plt.subplots()
    geometry(ax, data)
    positions = data["state"][:, :2]
    ax.update_datalim(np.vstack((positions-.3, positions+.3)))
    ax.autoscale_view()
    robot = Circle(positions[0], ROBOT_RADIUS, color="tab:blue")
    ax.add_patch(robot)
    trail, = ax.plot([], [])
    def frame(i):
        robot.center = positions[i]
        trail.set_data(*positions[:i+1].T)
        return robot, trail
    movie = FuncAnimation(fig, frame, frames=len(positions))
    movie.save(path, writer=PillowWriter(fps=max(1, round(1/float(data["dt"])))))
    plt.close(fig)
