from __future__ import annotations

import os
import random
import sys
from collections import deque
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ربط تلقائي بملف البيئة cyber_env.py
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = Path(CURRENT_DIR).parent
env_matches = list(ROOT_DIR.rglob("cyber_env.py"))
if not env_matches:
    raise FileNotFoundError(f"Could not find cyber_env.py anywhere under {ROOT_DIR}")
PHASE2_DIR = str(env_matches[0].parent)
if PHASE2_DIR not in sys.path:
    sys.path.insert(0, PHASE2_DIR)

from cyber_env import CyberVulnerabilityEnv


# ==============================================================================
# 1. الشبكة العصبية (Shared-Weight Per-Slot Q-Network + Dropout)
# ==============================================================================
class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.pool_size = (state_dim - 2) // 25
        self.feat_dim = 24

        self.slot_net = nn.Sequential(
            nn.Linear(self.feat_dim + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 3),
        )

        self.end_net = nn.Sequential(
            nn.Linear(self.feat_dim + 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        p = self.pool_size
        f = self.feat_dim

        slot_feats = x[:, : p * f].view(bsz, p, f)
        active = x[:, p * f : p * f + p].unsqueeze(-1)
        globals_ = x[:, p * f + p :]
        globals_exp = globals_.unsqueeze(1).expand(bsz, p, 2)

        slot_in = torch.cat([slot_feats, active, globals_exp], dim=-1)
        slot_q = self.slot_net(slot_in).reshape(bsz, p * 3)

        end_in = torch.cat([slot_feats.mean(dim=1), globals_], dim=-1)
        end_q = self.end_net(end_in)

        return torch.cat([slot_q, end_q], dim=-1)


# ==============================================================================
# 2. ذاكرة التجارب (Experience Replay Buffer)
# ==============================================================================
class ReplayBuffer:
    def __init__(self, capacity: int = 20_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, next_mask):
        self.buffer.append((state, action, reward, next_state, done, next_mask))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            np.array(next_masks, dtype=bool),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ==============================================================================
# 3. Double DQN Agent
# ==============================================================================
class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        lr: float = 5e-4,
        gamma: float = 0.2,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.998,
        batch_size: int = 64,
        target_update_freq: int = 20,
        buffer_capacity: int = 20_000,
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.learn_steps = 0

        self.policy_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.policy_net.parameters(), lr=lr, weight_decay=1e-4
        )
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(capacity=buffer_capacity)

    def select_action(
        self, state: np.ndarray, action_mask: np.ndarray, eval_mode: bool = False
    ) -> Tuple[int, float, float]:
        """يرجع: (القرار المختار، قيمة Q-Value، نسبة الثقة Softmax %)"""
        valid_actions = np.flatnonzero(action_mask)

        self.policy_net.eval()
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(state_t).squeeze(0).cpu().numpy()
        self.policy_net.train()

        masked_q = np.full_like(q_values, -1e9, dtype=np.float32)
        masked_q[valid_actions] = q_values[valid_actions]

        valid_q = q_values[valid_actions]
        exp_q = np.exp(valid_q - np.max(valid_q))
        probs = exp_q / np.sum(exp_q)

        if (not eval_mode) and (random.random() < self.epsilon):
            chosen_idx = random.randrange(len(valid_actions))
            action = int(valid_actions[chosen_idx])
        else:
            action = int(np.argmax(masked_q))
            chosen_idx = int(np.where(valid_actions == action)[0][0])

        return action, float(q_values[action]), float(probs[chosen_idx] * 100.0)

    def update(self) -> float | None:
        """تحديث خطوة واحدة باستخدام Double DQN."""
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, next_masks = self.memory.sample(
            self.batch_size
        )

        states_t = torch.tensor(states, device=self.device)
        actions_t = torch.tensor(actions, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, device=self.device)
        next_states_t = torch.tensor(next_states, device=self.device)
        dones_t = torch.tensor(dones, device=self.device)
        next_masks_t = torch.tensor(next_masks, device=self.device)

        self.policy_net.train()
        current_q = self.policy_net(states_t).gather(1, actions_t).squeeze(1)

        with torch.no_grad():
            next_policy_q = self.policy_net(next_states_t)
            next_policy_q[~next_masks_t] = -1e9
            best_next_actions = next_policy_q.argmax(dim=1, keepdim=True)

            next_target_q = self.target_net(next_states_t)
            max_next_q = next_target_q.gather(1, best_next_actions).squeeze(1)
            target_q = rewards_t + (1.0 - dones_t) * self.gamma * max_next_q

        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.policy_net.state_dict())


# ==============================================================================
# 4. Demo بسيط لحلقة واحدة
# ==============================================================================
def run_demo_episode(seed: int = 42):
    env = CyberVulnerabilityEnv(split="validation", seed=seed)
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
    )

    obs, info = env.reset(seed=seed)
    done = False
    step_num = 1

    print("=" * 72)
    print("  DOUBLE DQN AGENT - SINGLE EPISODE INTEGRATION DEMO")
    print("=" * 72)

    while not done:
        action, q_val, conf = agent.select_action(obs, info["action_mask"], eval_mode=True)
        obs, reward, terminated, truncated, info = env.step(action)
        d = info.get("step_details", {})

        if d.get("action") == "end_episode":
            print(f"[Step {step_num}] END EPISODE | Q: {q_val:+.2f} ({conf:.1f}%) | Reward: {reward:+.2f}")
        else:
            print(
                f"[Step {step_num}] Slot {d['slot']:02d} ({d['case_id']}) | {d['vuln_type']} (CVSS {d['cvss_score']})\n"
                f"         Decision: {d['action']} | Q: {q_val:+.2f} ({conf:.1f}%) | Outcome: {d['outcome']} | Reward: {reward:+.2f}"
            )
        step_num += 1
        done = terminated or truncated

    print("-" * 72)
    print(f"Total Episode Reward: {info['episode_reward']:+.2f}")
    print("Summary:", env.get_episode_summary())
    env.close()


if __name__ == "__main__":
    run_demo_episode()