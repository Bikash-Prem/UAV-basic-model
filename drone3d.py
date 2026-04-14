import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch
from stable_baselines3.common.env_checker import check_env


class DroneNavEnv(gym.Env):
    def __init__(self):
        super().__init__()

        self.map_size = 20.0
        self.max_steps = 1000
        self.num_lidar = 360

        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_lidar + 3,),  # 360 LIDAR + heading + goal_angle + goal_dist
            dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low = -1.0,
            high = 1.0,
            shape = (3,),   # [forward/back, left/right, up/down] — normalized
            dtype = np.float32
        )

        # Obstacles: list of (x, y, radius)
        self.obstacles = [
            (5,  5,  1.0),
            (8,  3,  1.5),
            (3,  8,  1.0),
            (10, 7,  2.0),
            (6,  12, 1.0),
            (13, 4,  1.0),
            (4,  15, 1.5),
            (15, 12, 1.0),
        ]

        self.drone_pos = np.zeros(3, dtype=np.float32)
        self.goal_pos = np.zeros(3, dtype=np.float32)
        self.prev_dist = 0.0
        self.steps = 0
        self.heading = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.steps = 0
        self.heading = 0.0

        # Fixed start and goal
        self.drone_pos = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.goal_pos = np.array([18.0, 18.0, 1.0], dtype=np.float32)
        self.prev_dist = np.linalg.norm(self.goal_pos - self.drone_pos)

        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1

        # Move drone — scale action to reasonable speed
        speed = 0.3
        self.drone_pos[0] += action[0] * speed
        self.drone_pos[1] += action[1] * speed
        self.drone_pos[2] += action[2] * speed * 0.5

        # Update heading from movement direction
        if abs(action[0]) > 0.01 or abs(action[1]) > 0.01:
            self.heading = np.arctan2(action[1], action[0])

        # Keep drone inside map
        self.drone_pos = np.clip(self.drone_pos, 0.1, self.map_size - 0.1)
        self.drone_pos[2] = np.clip(self.drone_pos[2], 0.2, 10.0)

        # Compute reward
        curr_dist = np.linalg.norm(self.goal_pos - self.drone_pos)
        reward = (self.prev_dist - curr_dist) * 2.0  # progress reward
        reward -= 0.01                                 # time penalty
        self.prev_dist = curr_dist

        # Check termination
        reached = curr_dist < 0.8
        crashed = self._check_collision()
        timeout = self.steps >= self.max_steps

        if reached:
            reward += 100.0
            print(f"GOAL REACHED in {self.steps} steps!")
        if crashed:
            reward -= 50.0

        terminated = reached or crashed
        truncated = timeout

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        lidar = self._simulate_lidar()           # shape (360,)
        goal_angle = np.arctan2(
                         self.goal_pos[1] - self.drone_pos[1],
                         self.goal_pos[0] - self.drone_pos[0]) / np.pi  # normalize -1 to 1
        goal_dist = np.linalg.norm(
                         self.goal_pos - self.drone_pos) / (self.map_size * 1.5)  # normalize 0 to 1
        heading = self.heading / np.pi             # normalize -1 to 1

        obs = np.concatenate([
            lidar,
            [heading, goal_angle, goal_dist]
        ]).astype(np.float32)

        return obs

    def _simulate_lidar(self):
        """Cast 360 rays from drone position, return normalized distances."""
        ranges = np.ones(self.num_lidar, dtype=np.float32)  # 1.0 = max range (normalized)
        max_range = 10.0

        for i in range(self.num_lidar):
            angle = 2 * np.pi * i / self.num_lidar
            dx = np.cos(angle)
            dy = np.sin(angle)

            min_dist = max_range

            # Check each obstacle
            for (ox, oy, radius) in self.obstacles:
                # Ray-circle intersection
                fx = self.drone_pos[0] - ox
                fy = self.drone_pos[1] - oy

                a = dx*dx + dy*dy
                b = 2 * (fx*dx + fy*dy)
                c = fx*fx + fy*fy - radius*radius

                discriminant = b*b - 4*a*c
                if discriminant >= 0:
                    t = (-b - np.sqrt(discriminant)) / (2*a)
                    if 0 < t < min_dist:
                        min_dist = t

            # Check map walls
            if dx > 0: min_dist = min(min_dist, (self.map_size - self.drone_pos[0]) / dx)
            if dx < 0: min_dist = min(min_dist, (0.1 - self.drone_pos[0]) / dx)
            if dy > 0: min_dist = min(min_dist, (self.map_size - self.drone_pos[1]) / dy)
            if dy < 0: min_dist = min(min_dist, (0.1 - self.drone_pos[1]) / dy)

            ranges[i] = np.clip(min_dist, 0.0, max_range) / max_range  # normalize

        return ranges

    def _check_collision(self):
        """Return True if drone is inside any obstacle."""
        for (ox, oy, radius) in self.obstacles:
            dist = np.sqrt((self.drone_pos[0]-ox)**2 + (self.drone_pos[1]-oy)**2)
            if dist < radius + 0.2:  # 0.2 = drone radius
                return True
        return False


# ── Run ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    env = DroneNavEnv()

    # Verify env is correct before training
    print("Checking environment...")
    check_env(env)
    print("Environment OK!")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./drone_tensorboard/"
    )

    print("Training...")
    model.learn(total_timesteps=1000000)
    model.save("drone_nav_policy")
    print("Saved!")

    # Test the trained model
    print("\nTesting trained model...")
    obs, _ = env.reset()
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            print("Episode done")
            obs, _ = env.reset()
