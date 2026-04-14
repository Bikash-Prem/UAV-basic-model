"""
1D Drone — TD3 with live Pygame visualizer
==========================================
State  : [height_error, velocity]          (2-dim)
Action : thrust  ∈ [-1, 1]  →  mapped to  [0, MAX_THRUST]
Reward : -|error| - 0.1*|vel| - 0.05*|action|

Run:   python drone1d_td3.py
Keys:  Q  — quit at any time
"""

import math, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pygame

# ──────────────────────────────────────────────────────────────
#  Physics / Env
# ──────────────────────────────────────────────────────────────
class Drone1DEnv:
    GRAVITY    = 9.81
    MASS       = 1.0
    MAX_THRUST = 20.0          # N  (hover needs ~9.81 N)
    DT         = 0.02          # 50 Hz
    MAX_HEIGHT = 10.0          # metres
    TARGET     = 5.0           # metres (centre)
    MAX_STEPS  = 300

    def reset(self):
        self.pos   = np.random.uniform(1.0, 9.0)
        self.vel   = np.random.uniform(-1.0, 1.0)
        self.steps = 0
        return self._obs()

    def _obs(self):
        # normalised so values stay ~[-1, 1]
        error = (self.pos - self.TARGET) / self.MAX_HEIGHT
        vel   =  self.vel / 10.0
        return np.array([error, vel], dtype=np.float32)

    def step(self, action):
        # action ∈ [-1,1] → thrust ∈ [0, MAX_THRUST]
        thrust = (action[0] + 1.0) * 0.5 * self.MAX_THRUST
        acc    = (thrust / self.MASS) - self.GRAVITY

        self.vel  += acc  * self.DT
        self.vel   = np.clip(self.vel, -15.0, 15.0)
        self.pos  += self.vel * self.DT
        self.pos   = np.clip(self.pos, 0.0, self.MAX_HEIGHT)
        self.steps += 1

        error      = self.pos - self.TARGET
        reward     = -abs(error) - 0.1 * abs(self.vel) - 0.05 * abs(action[0])

        terminated = self.pos <= 0.0 or self.pos >= self.MAX_HEIGHT
        truncated  = self.steps >= self.MAX_STEPS
        return self._obs(), reward, terminated, truncated


# ──────────────────────────────────────────────────────────────
#  TD3 Networks
# ──────────────────────────────────────────────────────────────
STATE_DIM  = 2
ACTION_DIM = 1
MAX_ACTION = 1.0

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 256), nn.ReLU(),
            nn.Linear(256, 256),       nn.ReLU(),
            nn.Linear(256, ACTION_DIM),nn.Tanh()
        )
    def forward(self, x):
        return self.net(x) * MAX_ACTION


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        in_dim = STATE_DIM + ACTION_DIM
        def block():
            return nn.Sequential(
                nn.Linear(in_dim, 256), nn.ReLU(),
                nn.Linear(256, 256),    nn.ReLU(),
                nn.Linear(256, 1)
            )
        self.q1, self.q2 = block(), block()

    def forward(self, s, a):
        x = torch.cat([s, a], dim=1)
        return self.q1(x), self.q2(x)

    def q1_only(self, s, a):
        return self.q1(torch.cat([s, a], dim=1))


# ──────────────────────────────────────────────────────────────
#  Replay Buffer
# ──────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, max_size=100_000):
        self.buf, self.ptr, self.max_size = [], 0, max_size

    def add(self, s, a, r, s2, done):
        t = (
            torch.tensor(s,    dtype=torch.float32),
            torch.tensor(a,    dtype=torch.float32),
            torch.tensor([r],  dtype=torch.float32),
            torch.tensor(s2,   dtype=torch.float32),
            torch.tensor([done], dtype=torch.float32),
        )
        if len(self.buf) < self.max_size: self.buf.append(t)
        else: self.buf[self.ptr] = t
        self.ptr = (self.ptr + 1) % self.max_size

    def sample(self, n):
        s,a,r,s2,d = zip(*random.sample(self.buf, n))
        return torch.stack(s),torch.stack(a),torch.stack(r),torch.stack(s2),torch.stack(d)

    def __len__(self): return len(self.buf)


# ──────────────────────────────────────────────────────────────
#  TD3 Agent
# ──────────────────────────────────────────────────────────────
BATCH_SIZE   = 256
GAMMA        = 0.99
TAU          = 0.005
LR           = 3e-4
POLICY_NOISE = 0.2
NOISE_CLIP   = 0.5
POLICY_DELAY = 2
WARMUP       = 1_000
EXPL_NOISE   = 0.15
SAVE_PATH    = "drone1d_td3.pth"

class TD3:
    def __init__(self):
        self.actor  = Actor();  self.actor_t  = Actor()
        self.critic = Critic(); self.critic_t = Critic()
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.a_opt  = optim.Adam(self.actor.parameters(),  lr=LR)
        self.c_opt  = optim.Adam(self.critic.parameters(), lr=LR)
        self.buf    = ReplayBuffer()
        self._step  = 0

    def act(self, state, noise=EXPL_NOISE):
        with torch.no_grad():
            a = self.actor(torch.tensor(state, dtype=torch.float32).unsqueeze(0)).squeeze(0)
        if noise: a += torch.randn_like(a) * noise
        return a.clamp(-MAX_ACTION, MAX_ACTION).numpy()

    def train(self):
        if len(self.buf) < BATCH_SIZE: return
        s,a,r,s2,d = self.buf.sample(BATCH_SIZE)

        with torch.no_grad():
            noise    = (torch.randn_like(a)*POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            na       = (self.actor_t(s2)+noise).clamp(-MAX_ACTION, MAX_ACTION)
            q1t,q2t  = self.critic_t(s2, na)
            target_q = r + GAMMA*(1-d)*torch.min(q1t, q2t)

        q1,q2 = self.critic(s,a)
        closs = ((q1-target_q)**2 + (q2-target_q)**2).mean()
        self.c_opt.zero_grad(); closs.backward(); self.c_opt.step()

        if self._step % POLICY_DELAY == 0:
            aloss = -self.critic.q1_only(s, self.actor(s)).mean()
            self.a_opt.zero_grad(); aloss.backward(); self.a_opt.step()
            for p,tp in zip(self.actor.parameters(),  self.actor_t.parameters()):
                tp.data.copy_(TAU*p.data + (1-TAU)*tp.data)
            for p,tp in zip(self.critic.parameters(), self.critic_t.parameters()):
                tp.data.copy_(TAU*p.data + (1-TAU)*tp.data)
        self._step += 1

    def save(self):
        torch.save({"actor": self.actor.state_dict(),
                    "critic": self.critic.state_dict()}, SAVE_PATH)

    def load(self):
        ck = torch.load(SAVE_PATH)
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
        self.actor.eval(); self.critic.eval()


# ──────────────────────────────────────────────────────────────
#  Pygame Renderer
# ──────────────────────────────────────────────────────────────
W, H       = 480, 640
FPS_TRAIN  = 0          # uncapped during training
FPS_EVAL   = 60

# dark industrial palette
BG         = (13,  17,  23)
GRID       = (30,  38,  48)
TARGET_COL = (255, 200,  40)
DRONE_COL  = (80, 200, 255)
TRAIL_COL  = (40, 100, 140)
TEXT_COL   = (200, 210, 220)
GOOD_COL   = (60, 220, 130)
BAD_COL    = (220, 80,  80)
THRUST_COL = (255, 140,  40)

MARGIN_X   = 80          # horizontal lane for the drone
LANE_X     = W // 2

def height_to_py(h):
    """Map physical height [0, MAX_HEIGHT] to pixel y (top=high)."""
    frac = h / Drone1DEnv.MAX_HEIGHT
    return int((1.0 - frac) * (H - 80) + 40)


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("1D Drone — TD3")
        self.clock  = pygame.font.init() or pygame.time.Clock()
        self.clock  = pygame.time.Clock()
        try:
            self.font_big  = pygame.font.SysFont("couriernew", 18, bold=True)
            self.font_sm   = pygame.font.SysFont("couriernew", 13)
        except:
            self.font_big  = pygame.font.SysFont(None, 20)
            self.font_sm   = pygame.font.SysFont(None, 14)
        self.trail  = []          # list of (x, py)

    def handle_events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT: sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_q: sys.exit()

    def draw(self, env, episode, total_steps, ep_reward, phase, action_val):
        self.handle_events()
        surf = self.screen
        surf.fill(BG)

        # ── grid lines ──
        for i in range(11):
            py = height_to_py(i)
            col = (50, 60, 72) if i != int(Drone1DEnv.TARGET) else (80, 70, 20)
            pygame.draw.line(surf, col, (0, py), (W, py), 1)
            lbl = self.font_sm.render(f"{i}m", True, (70, 80, 90))
            surf.blit(lbl, (8, py - 8))

        # ── target line ──
        ty = height_to_py(Drone1DEnv.TARGET)
        pygame.draw.line(surf, TARGET_COL, (MARGIN_X, ty), (W - MARGIN_X, ty), 2)
        lbl = self.font_sm.render("TARGET", True, TARGET_COL)
        surf.blit(lbl, (W - MARGIN_X + 4, ty - 8))

        # ── trail ──
        py_drone = height_to_py(env.pos)
        self.trail.append((LANE_X, py_drone))
        if len(self.trail) > 120: self.trail.pop(0)
        for i, (tx, ty_) in enumerate(self.trail):
            alpha = int(255 * i / len(self.trail))
            r,g,b = TRAIL_COL
            c = (min(r+alpha//4,255), min(g+alpha//4,255), min(b+alpha//4,255))
            pygame.draw.circle(surf, c, (tx, ty_), 2)

        # ── thrust flame ──
        thrust_norm = (action_val + 1.0) * 0.5     # 0..1
        flame_h     = int(thrust_norm * 40)
        if flame_h > 2:
            pygame.draw.polygon(surf, THRUST_COL, [
                (LANE_X - 8, py_drone + 10),
                (LANE_X + 8, py_drone + 10),
                (LANE_X,     py_drone + 10 + flame_h),
            ])

        # ── drone body ──
        error  = abs(env.pos - Drone1DEnv.TARGET)
        d_col  = GOOD_COL if error < 0.5 else (DRONE_COL if error < 2.0 else BAD_COL)
        pygame.draw.rect(surf, d_col,
                         pygame.Rect(LANE_X - 18, py_drone - 7, 36, 14), border_radius=4)
        pygame.draw.line(surf, d_col, (LANE_X-28, py_drone-4), (LANE_X-18, py_drone-4), 3)
        pygame.draw.line(surf, d_col, (LANE_X+18, py_drone-4), (LANE_X+28, py_drone-4), 3)

        # ── HUD ──
        phase_col = (100, 200, 255) if phase == "TRAIN" else (255, 200, 40)
        lines = [
            (f"[ {phase} ]",         phase_col),
            (f"Episode   {episode}",  TEXT_COL),
            (f"Steps     {total_steps:,}", TEXT_COL),
            (f"Ep reward {ep_reward:.1f}", GOOD_COL if ep_reward > -50 else TEXT_COL),
            (f"Height    {env.pos:.2f}m",  TEXT_COL),
            (f"Velocity  {env.vel:+.2f}",  TEXT_COL),
            (f"Thrust    {(action_val+1)*0.5*Drone1DEnv.MAX_THRUST:.1f}N", THRUST_COL),
            (f"Error     {env.pos-Drone1DEnv.TARGET:+.2f}m",
             GOOD_COL if abs(env.pos-Drone1DEnv.TARGET) < 0.3 else BAD_COL),
        ]
        hud_x, hud_y = 12, H - 170
        for txt, col in lines:
            surf.blit(self.font_big.render(txt, True, col), (hud_x, hud_y))
            hud_y += 20

        # ── thrust bar ──
        bar_x, bar_y, bar_w, bar_h = W-50, 60, 18, H-130
        pygame.draw.rect(surf, GRID, (bar_x, bar_y, bar_w, bar_h), border_radius=4)
        fill_h = int(thrust_norm * bar_h)
        pygame.draw.rect(surf, THRUST_COL,
                         (bar_x, bar_y + bar_h - fill_h, bar_w, fill_h), border_radius=3)
        lbl = self.font_sm.render("THR", True, TEXT_COL)
        surf.blit(lbl, (bar_x - 2, bar_y - 16))

        pygame.display.flip()

    def clear_trail(self):
        self.trail.clear()


# ──────────────────────────────────────────────────────────────
#  Training
# ──────────────────────────────────────────────────────────────
EPISODES   = 600
MAX_STEPS  = 300
RENDER_EVERY = 10          # render 1 in N episodes during training

def train():
    env      = Drone1DEnv()
    agent    = TD3()
    renderer = Renderer()
    rewards  = []
    total_steps = 0

    for ep in range(1, EPISODES + 1):
        state   = env.reset()
        ep_rew  = 0.0
        render  = (ep % RENDER_EVERY == 0)
        action  = np.array([0.0])
        renderer.clear_trail()

        for t in range(MAX_STEPS):
            if total_steps < WARMUP:
                action = np.random.uniform(-1, 1, size=(ACTION_DIM,))
            else:
                noise  = max(0.05, EXPL_NOISE * (1 - total_steps / (EPISODES * MAX_STEPS)))
                action = agent.act(state, noise=noise)

            next_state, reward, terminated, truncated = env.step(action)
            agent.buf.add(state, action, reward, next_state, float(terminated))
            agent.train()

            state        = next_state
            ep_rew      += reward
            total_steps += 1

            if render:
                renderer.draw(env, ep, total_steps, ep_rew, "TRAIN", action[0])
                renderer.clock.tick(60)

            if terminated or truncated:
                break

        rewards.append(ep_rew)
        avg = np.mean(rewards[-20:]) if len(rewards) >= 20 else np.mean(rewards)
        print(f"Ep {ep:4d} | Reward {ep_rew:8.1f} | Avg20 {avg:8.1f} | Steps {total_steps:7,}")

    agent.save()
    print(f"\nModel saved to {SAVE_PATH}")
    return agent, renderer


# ──────────────────────────────────────────────────────────────
#  Evaluation
# ──────────────────────────────────────────────────────────────
def evaluate(agent, renderer):
    env = Drone1DEnv()
    print("\n── EVAL (no noise) ── press Q to quit ──")
    ep = 0
    while True:
        state  = env.reset()
        ep_rew = 0.0
        ep    += 1
        renderer.clear_trail()

        for _ in range(MAX_STEPS * 3):
            action = agent.act(state, noise=0)
            state, reward, terminated, truncated, *_ = (*env.step(action), None)
            ep_rew += reward
            renderer.draw(env, ep, 0, ep_rew, "EVAL", action[0])
            renderer.clock.tick(FPS_EVAL)
            if terminated or truncated:
                break


# ──────────────────────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    trained_agent, renderer = train()
    evaluate(trained_agent, renderer)