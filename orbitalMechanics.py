import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

# Gravitational constant (m^3 kg^-1 s^-2)
G = 6.67430e-11

# Dictionary of known bodies with mass (kg), initial position (m), velocity (m/s)
common_bodies = {
    "sun": {
        "mass": 1.98847e30,
        "position": [0.0, 0.0],
        "velocity": [0.0, 0.0]
    },
    "mercury": {
        "mass": 3.3011e23,
        "position": [5.79e10, 0.0],
        "velocity": [0.0, 47400.0]
    },
    "venus": {
        "mass": 4.8675e24,
        "position": [1.082e11, 0.0],
        "velocity": [0.0, 35020.0]
    },
    "earth": {
        "mass": 5.9722e24,
        "position": [1.496e11, 0.0],
        "velocity": [0.0, 29780.0]
    },
    "moon": {
        "mass": 7.34767309e22,
        "position": [1.496e11 + 3.844e8, 0.0],  # Earth position + ~384,400 km
        "velocity": [0.0, 29780.0 + 1022.0]     # Earth orbital vel + moon orbital vel
    },
    "mars": {
        "mass": 6.4171e23,
        "position": [2.279e11, 0.0],
        "velocity": [0.0, 24070.0]
    },
    "jupiter": {
        "mass": 1.8982e27,
        "position": [7.785e11, 0.0],
        "velocity": [0.0, 13070.0]
    },
    "saturn": {
        "mass": 5.6834e26,
        "position": [1.433e12, 0.0],
        "velocity": [0.0, 9690.0]
    },
    "uranus": {
        "mass": 8.6810e25,
        "position": [2.877e12, 0.0],
        "velocity": [0.0, 6810.0]
    },
    "neptune": {
        "mass": 1.02413e26,
        "position": [4.503e12, 0.0],
        "velocity": [0.0, 5430.0]
    }
    # Add future moons, dwarf planets, asteroid belts here if desired
}

class Body:
    def __init__(self, name, mass, position, velocity):
        self.name = name
        self.mass = mass
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)

def create_body(name):
    name_lower = name.lower()
    if name_lower in common_bodies:
        info = common_bodies[name_lower]
        return Body(name, info["mass"], info["position"], info["velocity"])
    else:
        raise ValueError(f"Unknown body name '{name}'. Please add it to common_bodies or provide full parameters.")

def derivatives(state, masses):
    n = len(masses)
    pos = state[:2*n].reshape(n, 2)
    vel = state[2*n:].reshape(n, 2)
    accs = [np.zeros(2) for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                r_vec = pos[j] - pos[i]
                r = np.linalg.norm(r_vec)
                if r > 0:
                    accs[i] += G * masses[j] * r_vec / r**3
    return np.hstack([vel.flatten(), np.hstack(accs)])

def rk4_step(state, masses, dt):
    k1 = derivatives(state, masses)
    k2 = derivatives(state + 0.5*dt*k1, masses)
    k3 = derivatives(state + 0.5*dt*k2, masses)
    k4 = derivatives(state + dt*k3, masses)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def get_bodies_from_input(user_input):
    user_input = user_input.strip().lower()
    bodies = []
    if user_input == "solar system":
        # Load all known bodies in common_bodies dictionary
        for name in common_bodies:
            info = common_bodies[name]
            bodies.append(Body(name, info["mass"], info["position"], info["velocity"]))
    else:
        # Split input by commas and create bodies by name
        names = [n.strip() for n in user_input.split(",") if n.strip()]
        if not names:
            raise ValueError("No valid body names entered.")
        for name in names:
            bodies.append(create_body(name))
    return bodies

# --- User input ---
print("Enter names of bodies to simulate (e.g. Sun, Earth, Mars), or type 'Solar System' to load all bodies:")
user_input = input()

try:
    bodies = get_bodies_from_input(user_input)
except ValueError as e:
    print(f"Input error: {e}")
    exit(1)

if len(bodies) < 2:
    print("Please input at least two bodies to simulate.")
    exit(1)

# Shift all bodies to center of mass frame
total_mass = sum(b.mass for b in bodies)
com_pos = sum(b.mass * b.position for b in bodies) / total_mass
com_vel = sum(b.mass * b.velocity for b in bodies) / total_mass
for b in bodies:
    b.position -= com_pos
    b.velocity -= com_vel

masses = [b.mass for b in bodies]

# Initial state vector (positions and velocities)
state = np.hstack([np.hstack([b.position for b in bodies]),
                   np.hstack([b.velocity for b in bodies])])

# Simulation timestep (1 hour)
dt = 60.0 * 60.0

# Set up matplotlib plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_aspect('equal')

max_dist = max(np.linalg.norm(b.position) for b in bodies) * 2
if max_dist == 0:
    max_dist = 1e11  # fallback if all start at origin
ax.set_xlim(-max_dist, max_dist)
ax.set_ylim(-max_dist, max_dist)
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Orbital Mechanics Simulator")

lines = []
points = []
for _ in bodies:
    line, = ax.plot([], [], lw=1)
    point, = ax.plot([], [], 'o', ms=6)
    lines.append(line)
    points.append(point)

time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

positions_history = [[] for _ in bodies]
current_state = state.copy()

def init():
    for line, point in zip(lines, points):
        line.set_data([], [])
        point.set_data([], [])
    time_text.set_text('')
    return lines + points + [time_text]

def animate(frame):
    global current_state, positions_history

    # Advance simulation by one RK4 step
    current_state = rk4_step(current_state, masses, dt)
    pos = current_state[:2*len(bodies)].reshape(len(bodies), 2)

    for i in range(len(bodies)):
        positions_history[i].append(pos[i].copy())
        trail = np.array(positions_history[i])
        lines[i].set_data(trail[:,0], trail[:,1])
        points[i].set_data([pos[i,0]], [pos[i,1]])

    elapsed_seconds = frame * dt
    elapsed_days = elapsed_seconds / (3600 * 24)
    elapsed_years = elapsed_days / 365.25
    time_text.set_text(f"Time: {elapsed_days:.1f} days ({elapsed_years:.3f} years)")

    return lines + points + [time_text]

ani = animation.FuncAnimation(
    fig,
    animate,
    frames=None,  # run indefinitely
    init_func=init,
    interval=10,
    blit=True,
    repeat=True
)

plt.show()
