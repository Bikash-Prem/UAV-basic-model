import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from stable_baselines3 import PPO
from drone3d import DroneNavEnv


class DynamicDroneNavEnv(DroneNavEnv):
    """Extends DroneNavEnv with dynamic obstacles."""

    def __init__(self):
        super().__init__()
        # Dynamic obstacle state: (x, y, radius, vx, vy)
        self.dynamic_obstacles = [
            [5.0,  5.0,  0.8,  0.05,  0.03],
            [8.0,  3.0,  0.8, -0.04,  0.05],
            [3.0,  8.0,  0.8,  0.03, -0.04],
            [10.0, 7.0,  1.0, -0.03, -0.03],
            [6.0,  12.0, 0.8,  0.04,  0.02],
            [13.0, 4.0,  0.8, -0.05,  0.04],
            [4.0,  15.0, 0.8,  0.03, -0.05],
            [15.0, 12.0, 0.8, -0.04,  0.03],
        ]

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # Reset obstacles to starting positions
        self.dynamic_obstacles = [
            [5.0,  5.0,  0.8,  0.05,  0.03],
            [8.0,  3.0,  0.8, -0.04,  0.05],
            [3.0,  8.0,  0.8,  0.03, -0.04],
            [10.0, 7.0,  1.0, -0.03, -0.03],
            [6.0,  12.0, 0.8,  0.04,  0.02],
            [13.0, 4.0,  0.8, -0.05,  0.04],
            [4.0,  15.0, 0.8,  0.03, -0.05],
            [15.0, 12.0, 0.8, -0.04,  0.03],
        ]
        self._sync_obstacles()
        return obs, info

    def step(self, action):
        self._move_obstacles()
        self._sync_obstacles()
        return super().step(action)

    def _move_obstacles(self):
        """Move obstacles and bounce off walls."""
        for obs in self.dynamic_obstacles:
            obs[0] += obs[3]
            obs[1] += obs[4]
            # Bounce off walls
            if obs[0] < obs[2] or obs[0] > self.map_size - obs[2]:
                obs[3] *= -1
            if obs[1] < obs[2] or obs[1] > self.map_size - obs[2]:
                obs[4] *= -1
            obs[0] = np.clip(obs[0], obs[2], self.map_size - obs[2])
            obs[1] = np.clip(obs[1], obs[2], self.map_size - obs[2])

    def _sync_obstacles(self):
        """Sync dynamic obstacles to parent class obstacles list."""
        self.obstacles = [(o[0], o[1], o[2]) for o in self.dynamic_obstacles]


# ── 3D Renderer ───────────────────────────────────────────────────
class Renderer3D:
    def __init__(self, map_size):
        self.map_size = map_size
        plt.ion()
        self.fig = plt.figure(figsize=(12, 9))
        self.ax  = self.fig.add_subplot(111, projection='3d')
        self.fig.patch.set_facecolor('#0d0d1a')

    def draw_sphere(self, ax, cx, cy, cz, radius, color, alpha=0.5):
        """Draw a sphere for obstacles."""
        u = np.linspace(0, 2*np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = cx + radius * np.outer(np.cos(u), np.sin(v))
        y = cy + radius * np.outer(np.sin(u), np.sin(v))
        z = cz + radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, color=color, alpha=alpha, linewidth=0)

    def draw_drone(self, ax, pos, heading):
        """Draw drone as cross shape."""
        x, y, z = pos
        size     = 0.4
        cos_h    = np.cos(heading)
        sin_h    = np.sin(heading)

        # Drone arms
        for angle in [0, np.pi/2]:
            dx = np.cos(heading + angle) * size
            dy = np.sin(heading + angle) * size
            ax.plot([x-dx, x+dx], [y-dy, y+dy], [z, z],
                    color='white', linewidth=3, zorder=10)

        # Rotors
        for angle in [0, np.pi/2, np.pi, 3*np.pi/2]:
            rx = x + np.cos(heading + angle) * size
            ry = y + np.sin(heading + angle) * size
            theta = np.linspace(0, 2*np.pi, 20)
            r     = 0.2
            ax.plot(rx + r*np.cos(theta),
                    ry + r*np.sin(theta),
                    [z]*20, color='cyan', linewidth=1.5, alpha=0.8)

        # Drone body
        ax.scatter([x], [y], [z], color='white', s=80, zorder=11)

    def draw_lidar(self, ax, drone_pos, lidar_ranges, max_range=10.0):
        """Draw LIDAR rays in 3D."""
        for i in range(0, 360, 20):
            angle    = 2 * np.pi * i / 360
            distance = lidar_ranges[i] * max_range
            ex = drone_pos[0] + np.cos(angle) * distance
            ey = drone_pos[1] + np.sin(angle) * distance
            ez = drone_pos[2]

            # Color ray based on distance — red=close, green=far
            ratio = lidar_ranges[i]
            color = (1-ratio, ratio*0.8, 0)
            ax.plot([drone_pos[0], ex], [drone_pos[1], ey], [ez, ez],
                    color=color, alpha=0.25, linewidth=0.8)

    def render(self, env, step, total_reward, path):
        ax = self.ax
        ax.clear()

        # Style
        ax.set_facecolor('#0d0d1a')
        ax.set_xlim(0, self.map_size)
        ax.set_ylim(0, self.map_size)
        ax.set_zlim(0, 12)
        ax.set_xlabel('X', color='white')
        ax.set_ylabel('Y', color='white')
        ax.set_zlabel('Z', color='white')
        ax.tick_params(colors='white')
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('#333355')
        ax.yaxis.pane.set_edgecolor('#333355')
        ax.zaxis.pane.set_edgecolor('#333355')
        self.fig.patch.set_facecolor('#0d0d1a')

        dist = np.linalg.norm(env.goal_pos - env.drone_pos)
        ax.set_title(
            f"Step: {step}  |  Reward: {total_reward:.1f}  |  Dist to Goal: {dist:.1f}m",
            color='white', fontsize=12, pad=15)

        # Floor grid
        grid_lines = np.arange(0, self.map_size+1, 2)
        for g in grid_lines:
            ax.plot([g, g], [0, self.map_size], [0, 0],
                    color='#222244', linewidth=0.5, alpha=0.5)
            ax.plot([0, self.map_size], [g, g], [0, 0],
                    color='#222244', linewidth=0.5, alpha=0.5)

        # Dynamic obstacles as spheres
        for obs in env.dynamic_obstacles:
            ox, oy, radius = obs[0], obs[1], obs[2]
            # Draw at drone height
            self.draw_sphere(ax, ox, oy, env.drone_pos[2],
                             radius, color='#e63946', alpha=0.6)
            # Shadow on floor
            self.draw_sphere(ax, ox, oy, 0,
                             radius*0.3, color='#e63946', alpha=0.2)
            # Velocity arrow
            ax.quiver(ox, oy, env.drone_pos[2],
                      obs[3]*10, obs[4]*10, 0,
                      color='#ff6b6b', alpha=0.7, arrow_length_ratio=0.3)

        # START marker
        ax.scatter([1.0], [1.0], [0.1],
                   color='#ffd166', s=200, marker='s', zorder=10)
        ax.text(1.0, 1.0, 0.5, 'START', color='#ffd166',
                fontsize=9, fontweight='bold')

        # GOAL marker
        self.draw_sphere(ax, env.goal_pos[0], env.goal_pos[1],
                         env.goal_pos[2], 0.8, color='#06d6a0', alpha=0.7)
        ax.text(env.goal_pos[0], env.goal_pos[1], env.goal_pos[2]+1.2,
                'GOAL', color='#06d6a0', fontsize=10, fontweight='bold')

        # Path trail
        if len(path) > 1:
            path = np.array(path)
            # Color path from blue (old) to white (recent)
            for i in range(len(path)-1):
                alpha = (i / len(path)) * 0.8 + 0.2
                ax.plot(path[i:i+2, 0], path[i:i+2, 1], path[i:i+2, 2],
                        color='#00b4d8', alpha=alpha, linewidth=1.5)

        # LIDAR rays
        lidar_ranges = env._simulate_lidar()
        self.draw_lidar(ax, env.drone_pos, lidar_ranges)

        # Drone
        self.draw_drone(ax, env.drone_pos, env.heading)

        # Goal direction arrow
        goal_dir = env.goal_pos - env.drone_pos
        goal_dir = goal_dir / (np.linalg.norm(goal_dir) + 1e-6) * 2.0
        ax.quiver(env.drone_pos[0], env.drone_pos[1], env.drone_pos[2],
                  goal_dir[0], goal_dir[1], goal_dir[2],
                  color='#06d6a0', arrow_length_ratio=0.3, linewidth=2)

        # Legend text
        ax.text2D(0.02, 0.95, "● Red spheres = dynamic obstacles",
                  transform=ax.transAxes, color='#e63946', fontsize=8)
        ax.text2D(0.02, 0.91, "● Cyan = LIDAR rays",
                  transform=ax.transAxes, color='cyan', fontsize=8)
        ax.text2D(0.02, 0.87, "● Blue trail = flight path",
                  transform=ax.transAxes, color='#00b4d8', fontsize=8)
        ax.text2D(0.02, 0.83, "● Green arrow = goal direction",
                  transform=ax.transAxes, color='#06d6a0', fontsize=8)

        plt.tight_layout()
        plt.pause(0.001)

    def show_result(self, result):
        colors = {
            "GOAL REACHED": "#06d6a0",
            "CRASHED":      "#e63946",
            "TIMEOUT":      "#ffd166"
        }
        color = colors.get(result, "white")
        self.ax.text2D(0.5, 0.5, result,
                       transform=self.ax.transAxes,
                       color=color, fontsize=24, fontweight='bold',
                       ha='center', va='center',
                       bbox=dict(boxstyle='round', facecolor='#0d0d1a',
                                 alpha=0.9, edgecolor=color))
        plt.pause(1.5)


# ── Main ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    env      = DynamicDroneNavEnv()
    model    = PPO.load("drone_nav_policy", env=env)
    renderer = Renderer3D(map_size=env.map_size)

    print("Loaded model — running 3D simulation with dynamic obstacles\n")

    num_episodes = 5

    for episode in range(num_episodes):
        obs, _       = env.reset()
        total_reward = 0.0
        steps        = 0
        done         = False
        path         = [env.drone_pos.copy()]

        print(f"Episode {episode+1} start")

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)

            total_reward += reward
            steps        += 1
            done          = terminated or truncated

            path.append(env.drone_pos.copy())
            renderer.render(env, steps, total_reward, path)

        # Result
        reached = np.linalg.norm(env.goal_pos - env.drone_pos) < 0.8
        crashed = env._check_collision()

        if reached:
            result = "GOAL REACHED"
        elif crashed:
            result = "CRASHED"
        else:
            result = "TIMEOUT"

        print(f"Episode {episode+1} — {result} | steps={steps} | reward={total_reward:.1f}\n")
        renderer.show_result(result)

    plt.ioff()
    plt.show()
# ```

# **What you'll see:**
# ```
# 3D dark space
# Red spheres     = obstacles moving and bouncing off walls
# Red arrows      = obstacle velocity direction
# Green sphere    = GOAL
# Yellow square   = START
# White cross     = drone with spinning rotors
# Blue trail      = flight path (fades old → bright recent)
# Colored rays    = LIDAR (red=close, green=far)
# Green arrow     = direction to goal
