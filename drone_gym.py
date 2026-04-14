import gymnasium as gym
import numpy as np
from controller import Supervisor
import math


class WebotsGymEnv(gym.Env):
    """
    Wraps Webots Mavic2Pro as a Gymnasium environment.
    No GPS — uses LIDAR + compass + IMU only.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()

        # ── Webots setup ──────────────────────────────────────
        self.robot = Supervisor()
        self.timestep = int(self.robot.getBasicTimeStep())

        # ── Nodes ─────────────────────────────────────────────
        self.drone_node = self.robot.getFromDef("MAVIC2PRO")
        self.goal_node = self.robot.getFromDef("GOAL")
        self.start_node = self.robot.getFromDef("START")

        if not self.drone_node:
            raise RuntimeError("MAVIC2PRO DEF not found in world")
        if not self.goal_node:
            raise RuntimeError("GOAL DEF not found in world")
        if not self.start_node:
            raise RuntimeError("START DEF not found in world")

        # ── Sensors ───────────────────────────────────────────
        self.imu = self.robot.getDevice("inertial unit")
        self.imu.enable(self.timestep)

        self.gyro = self.robot.getDevice("gyro")
        self.gyro.enable(self.timestep)

        self.compass = self.robot.getDevice("compass")
        self.compass.enable(self.timestep)

        self.lidar = self.robot.getDevice("lidar")
        if self.lidar:
            self.lidar.enable(self.timestep)
            self.lidar.enablePointCloud()
            self.num_lidar = self.lidar.getHorizontalResolution()
            print(f"LIDAR enabled — {self.num_lidar} rays")
        else:
            raise RuntimeError("LIDAR not found — add it to .wbt first")

        # ── Motors ────────────────────────────────────────────
        self.fl = self.robot.getDevice("front left propeller")
        self.fr = self.robot.getDevice("front right propeller")
        self.rl = self.robot.getDevice("rear left propeller")
        self.rr = self.robot.getDevice("rear right propeller")
        for m in [self.fl, self.fr, self.rl, self.rr]:
            m.setPosition(float('inf'))
            m.setVelocity(0.0)

        # ── PID constants (from working controller) ───────────
        self.K_VERTICAL_THRUST = 68.5
        self.K_VERTICAL_OFFSET = 0.6
        self.K_VERTICAL_P = 3.0
        self.K_ROLL_P = 50.0
        self.K_PITCH_P = 30.0
        self.MAX_YAW_DISTURBANCE = 0.4
        self.MAX_PITCH_DISTURBANCE = -1
        self.target_altitude = 5.0

        # ── RL spaces ─────────────────────────────────────────
        # Observation: LIDAR(360) + heading(1) + goal_angle(1) + goal_dist(1) + altitude(1)
        self.obs_size = self.num_lidar + 4
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.obs_size,),
            dtype=np.float32
        )

        # Action: [yaw_rate, pitch, altitude_target] all in -1 to 1
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )

        # ── Episode tracking ──────────────────────────────────
        self.max_steps = 2000
        self.steps = 0
        self.prev_dist = 0.0

        # Get start and goal positions
        goal_pos = self.goal_node.getPosition()
        start_pos = self.start_node.getPosition()
        self.goal_xy = [goal_pos[0], goal_pos[1]]
        self.start_xy = [start_pos[0], start_pos[1]]

        print(f"START: ({self.start_xy[0]:.2f}, {self.start_xy[1]:.2f})")
        print(f"GOAL:  ({self.goal_xy[0]:.2f},  {self.goal_xy[1]:.2f})")
        print(f"Observation size: {self.obs_size}")
        print("WebotsGymEnv ready!")

    # ── Helpers ───────────────────────────────────────────────────

    def clamp(self, v, lo, hi):
        return max(min(v, hi), lo)

    def get_heading(self):
        c = self.compass.getValues()
        return math.atan2(c[0], c[1])

    def get_lidar_obs(self):
        """Return normalized LIDAR ranges."""
        ranges = self.lidar.getRangeImage()
        max_range = self.lidar.getMaxRange()
        if not ranges:
            return np.ones(self.num_lidar, dtype=np.float32)
        arr = np.array(ranges, dtype=np.float32)
        arr = np.clip(arr, 0.0, max_range) / max_range  # normalize 0-1
        return arr

    def get_obs(self):
        """Build observation vector."""
        lidar = self.get_lidar_obs()  # (num_lidar,)
        pos = self.drone_node.getPosition()
        heading = self.get_heading()

        goal_angle = math.atan2(
            self.goal_xy[1] - pos[1],
            self.goal_xy[0] - pos[0]) / math.pi  # -1 to 1

        goal_dist = math.sqrt(
            (self.goal_xy[0] - pos[0]) ** 2 +
            (self.goal_xy[1] - pos[1]) ** 2)
        goal_dist_norm = self.clamp(goal_dist / 50.0, 0.0, 1.0)  # normalize

        altitude_norm = self.clamp(pos[2] / 20.0, 0.0, 1.0)
        heading_norm = heading / math.pi  # -1 to 1

        obs = np.concatenate([
            lidar,
            [heading_norm, goal_angle, goal_dist_norm, altitude_norm]
        ]).astype(np.float32)

        return obs

    def apply_action(self, action, roll, pitch, roll_acc, pitch_acc, altitude):
        """
        Convert RL action [-1,1] into motor commands via PID.
        action[0] = yaw rate   (-1=left, +1=right)
        action[1] = pitch      (-1=backward, +1=forward)
        action[2] = altitude   (-1=descend, +1=ascend)
        """
        yaw_d = float(action[0]) * self.MAX_YAW_DISTURBANCE
        pitch_d = float(action[1]) * abs(self.MAX_PITCH_DISTURBANCE)

        # Map action[2] to target altitude adjustment
        self.target_altitude += float(action[2]) * 0.1
        self.target_altitude = self.clamp(self.target_altitude, 1.0, 15.0)

        roll_input = self.K_ROLL_P * self.clamp(roll, -1, 1) + roll_acc
        pitch_input = self.K_PITCH_P * self.clamp(pitch, -1, 1) + pitch_acc + pitch_d

        clamped_diff = self.clamp(
            self.target_altitude - altitude + self.K_VERTICAL_OFFSET, -1, 1)
        vertical_input = self.K_VERTICAL_P * pow(clamped_diff, 3.0)

        fl = self.K_VERTICAL_THRUST + vertical_input - yaw_d + pitch_input - roll_input
        fr = self.K_VERTICAL_THRUST + vertical_input + yaw_d + pitch_input + roll_input
        rl = self.K_VERTICAL_THRUST + vertical_input + yaw_d - pitch_input - roll_input
        rr = self.K_VERTICAL_THRUST + vertical_input - yaw_d - pitch_input + roll_input

        self.fl.setVelocity(fl)
        self.fr.setVelocity(-fr)
        self.rl.setVelocity(-rl)
        self.rr.setVelocity(rr)

    def stop_motors(self):
        for m in [self.fl, self.fr, self.rl, self.rr]:
            m.setVelocity(0.0)

    # ── Gym interface ─────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reset drone to start position
        start_pos = self.start_node.getPosition()
        self.drone_node.getField("translation").setSFVec3f(
            [start_pos[0], start_pos[1], 0.5])
        self.drone_node.getField("rotation").setSFRotation([0, 0, 1, 0])

        # Reset motors
        self.stop_motors()

        # Step once to let physics settle
        self.robot.step(self.timestep)

        # Reset tracking
        self.steps = 0
        self.target_altitude = 5.0
        pos = self.drone_node.getPosition()
        self.prev_dist = math.sqrt(
            (self.goal_xy[0] - pos[0]) ** 2 +
            (self.goal_xy[1] - pos[1]) ** 2)

        return self.get_obs(), {}

    def step(self, action):
        # Apply action to motors
        roll, pitch, _ = self.imu.getRollPitchYaw()
        roll_acc, pitch_acc, _ = self.gyro.getValues()
        pos = self.drone_node.getPosition()
        altitude = pos[2]

        self.apply_action(action, roll, pitch, roll_acc, pitch_acc, altitude)

        # Step simulation
        self.robot.step(self.timestep)
        self.steps += 1

        # New state
        pos = self.drone_node.getPosition()
        altitude = pos[2]
        dist = math.sqrt(
            (self.goal_xy[0] - pos[0]) ** 2 +
            (self.goal_xy[1] - pos[1]) ** 2)

        # ── Reward ────────────────────────────────────────────
        reward = (self.prev_dist - dist) * 2.0  # progress
        reward -= 0.01  # time penalty
        self.prev_dist = dist

        # Check LIDAR for collision
        lidar_ranges = self.lidar.getRangeImage()
        min_lidar = min(lidar_ranges) if lidar_ranges else 999

        reached = dist < 1.5
        crashed = min_lidar < 0.3 or altitude < 0.2
        timeout = self.steps >= self.max_steps

        if reached:
            reward += 100.0
            print(f"GOAL REACHED in {self.steps} steps!")
        if crashed:
            reward -= 50.0
            print(f"CRASHED — lidar={min_lidar:.2f} alt={altitude:.2f}")

        terminated = reached or crashed
        truncated = timeout

        obs = self.get_obs()
        info = {
            "dist": dist,
            "altitude": altitude,
            "min_lidar": min_lidar,
            "steps": self.steps
        }

        return obs, reward, terminated, truncated, info

#
# ```
#
# ** Your
# folder
# should
# look
# like: **
# ```
# controllers /
# mavic2pro /
# mavic2pro.py        ← original
# controller
# webots_env.py       ← this
# file
# train_webots.py     ← training
# script(step
# 2)