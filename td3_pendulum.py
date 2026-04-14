import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import numpy as np
import random
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
#  Environment
# ─────────────────────────────────────────────
env = gym.make("Pendulum-v1")

STATE_DIM   = env.observation_space.shape[0]   # 3
ACTION_DIM  = env.action_space.shape[0]         # 1
MAX_ACTION  = float(env.action_space.high[0])   # 2.0

# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────
BUFFER_MAX    = 100_000
BATCH_SIZE    = 512
GAMMA         = 0.99
TAU           = 0.005
LR_ACTOR      = 3e-4
LR_CRITIC     = 3e-4
POLICY_NOISE  = 0.2
NOISE_CLIP    = 0.5
POLICY_DELAY  = 2
EXPL_NOISE    = 0.1
WARMUP_STEPS  = 1_000
EPISODES      = 1_000
MAX_STEPS     = 200
SAVE_PATH     = "td3_pendulum.pth"

# ─────────────────────────────────────────────
#  Networks
# ─────────────────────────────────────────────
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

        self.q1 = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),    nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),    nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, s, a):
        x = torch.cat([s, a], dim=1)
        return self.q1(x), self.q2(x)

    def q1_only(self, s, a):
        return self.q1(torch.cat([s, a], dim=1))


# ─────────────────────────────────────────────
#  Replay Buffer  (list-based ring buffer,
#  stores tensors → zero-copy sampling)
# ─────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, max_size):
        self.max_size = max_size
        self.buf      = []
        self.ptr      = 0

    def add(self, state, action, reward, next_state, done):
        transition = (
            torch.tensor(state,      dtype=torch.float32),
            torch.tensor(action,     dtype=torch.float32),
            torch.tensor([reward],   dtype=torch.float32),
            torch.tensor(next_state, dtype=torch.float32),
            torch.tensor([done],     dtype=torch.float32),
        )
        if len(self.buf) < self.max_size:
            self.buf.append(transition)
        else:
            self.buf[self.ptr] = transition
        self.ptr = (self.ptr + 1) % self.max_size

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.stack(s),
            torch.stack(a),
            torch.stack(r),
            torch.stack(s2),
            torch.stack(d),
        )

    def __len__(self):
        return len(self.buf)


# ─────────────────────────────────────────────
#  TD3 Agent
# ─────────────────────────────────────────────
class TD3:
    def __init__(self):
        self.actor         = Actor()
        self.actor_target  = Actor()
        self.critic        = Critic()
        self.critic_target = Critic()

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=LR_ACTOR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)

        self.buffer = ReplayBuffer(BUFFER_MAX)
        self._step  = 0

    # ── action selection ──────────────────────
    def select_action(self, state, noise=EXPL_NOISE):
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            a = self.actor(s).squeeze(0)
        if noise:
            a += torch.randn_like(a) * noise
        return a.clamp(-MAX_ACTION, MAX_ACTION).numpy()

    # ── single training step ──────────────────
    def train_step(self):
        if len(self.buffer) < BATCH_SIZE:
            return

        s, a, r, s2, d = self.buffer.sample(BATCH_SIZE)

        with torch.no_grad():
            noise       = (torch.randn_like(a) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            next_action = (self.actor_target(s2) + noise).clamp(-MAX_ACTION, MAX_ACTION)
            q1_t, q2_t  = self.critic_target(s2, next_action)
            target_q    = r + GAMMA * (1 - d) * torch.min(q1_t, q2_t)

        q1, q2 = self.critic(s, a)
        critic_loss = ((q1 - target_q)**2 + (q2 - target_q)**2).mean()

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # delayed actor + soft updates
        if self._step % POLICY_DELAY == 0:
            actor_loss = -self.critic.q1_only(s, self.actor(s)).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            self._soft_update(self.actor,  self.actor_target)
            self._soft_update(self.critic, self.critic_target)

        self._step += 1

    @staticmethod
    def _soft_update(net, target):
        for p, tp in zip(net.parameters(), target.parameters()):
            tp.data.copy_(TAU * p.data + (1 - TAU) * tp.data)

    # ── save / load ───────────────────────────
    def save(self, path=SAVE_PATH):
        torch.save({
            "actor":  self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)
        print(f"Saved → {path}")

    def load(self, path=SAVE_PATH):
        ckpt = torch.load(path)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor.eval()
        self.critic.eval()
        print(f"Loaded ← {path}")


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────
def train():
    agent   = TD3()
    rewards = []
    total_steps = 0

    for ep in range(EPISODES):
        state, _ = env.reset()
        ep_reward = 0

        for t in range(MAX_STEPS):
            # warm-up: pure random exploration
            if total_steps < WARMUP_STEPS:
                action = env.action_space.sample()
            else:
                noise = max(0.05, EXPL_NOISE * (1 - total_steps / (EPISODES * MAX_STEPS)))
                action = agent.select_action(state, noise=noise)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated  # don't mask bootstrap on time-limit truncation

            agent.buffer.add(state, action, reward, next_state, float(done))
            agent.train_step()

            state       = next_state
            ep_reward  += reward
            total_steps += 1

            if terminated or truncated:
                break

        rewards.append(ep_reward)
        if len(rewards) >= 20 and np.mean(rewards[-20:]) > -150:
            print("Converged — stopping early")
            break
        print(f"Episode {ep+1:4d} | Reward {ep_reward:8.2f} | Steps {total_steps:7d}")

    agent.save()

    # plot
    plt.figure(figsize=(10, 4))
    plt.plot(rewards, alpha=0.4, label="raw")
    window = 20
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode="valid")
        plt.plot(range(window-1, len(rewards)), moving_avg, label=f"{window}-ep avg")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("TD3 – Pendulum-v1")
    plt.legend()
    plt.tight_layout()
    plt.savefig("td3_rewards.png", dpi=150)
    plt.show()

    return agent


# ─────────────────────────────────────────────
#  Evaluation loop
# ─────────────────────────────────────────────
def evaluate(agent=None, path=SAVE_PATH):
    if agent is None:
        agent = TD3()
        agent.load(path)

    eval_env = gym.make("Pendulum-v1", render_mode="human")
    state, _ = eval_env.reset()

    for _ in range(10_000):
        action = agent.select_action(state, noise=0)   # no exploration noise
        state, _, term, trunc, _ = eval_env.step(action)
        if term or trunc:
            state, _ = eval_env.reset()

    eval_env.close()


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    trained_agent = train()
    evaluate(trained_agent)