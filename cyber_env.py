from __future__ import annotations

import argparse
import os
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CyberVulnerabilityEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        phase1_dir: Optional[str] = None,
        split: str = "train",
        pool_size: int = 10,
        inspection_budget: int = 5,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        false_positive_penalty: float = -2.0,
        false_negative_penalty: float = -4.0,
        true_positive_reward: float = 3.0,
        true_negative_reward: float = 1.0,
        defer_penalty: float = -0.15,
        decision_cost: float = -0.05,
    ):
        super().__init__()
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be 'train', 'validation', or 'test'")
        if pool_size < 1 or inspection_budget < 1 or inspection_budget > pool_size:
            raise ValueError("Require 1 <= inspection_budget <= pool_size")
        if render_mode not in (None, "human", "ansi"):
            raise ValueError("render_mode must be None, 'human', or 'ansi'")

        self.phase1_dir = phase1_dir or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "phase1")
        )
        self.split = split
        self.pool_size = int(pool_size)
        self.inspection_budget = int(inspection_budget)
        self.render_mode = render_mode
        self.rewards = {
            "tp": float(true_positive_reward),
            "tn": float(true_negative_reward),
            "fp": float(false_positive_penalty),
            "fn": float(false_negative_penalty),
            "defer": float(defer_penalty),
            "cost": float(decision_cost),
        }

        (
            self.feature_names,
            self.X,
            self.y,
            self.case_ids,
            self.metadata_map,
        ) = self._load_phase1(self.phase1_dir, split)

        if len(self.X) < self.pool_size:
            raise ValueError(
                f"Split '{split}' has {len(self.X)} cases, fewer than pool_size={pool_size}"
            )
        if self.X.shape[1] != 24:
            raise ValueError(
                f"Expected Phase 1 recommended 24 features, found {self.X.shape[1]}"
            )
        if not np.isfinite(self.X).all() or np.any(self.X < 0) or np.any(self.X > 1):
            raise ValueError("Phase 1 default features must be finite and within [0, 1]")

        self.action_space = spaces.Discrete(self.pool_size * 3 + 1)
        obs_size = self.pool_size * 24 + self.pool_size + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        self.np_random = None
        self._pool_X = None
        self._pool_y = None
        self._pool_case_ids = []
        self._active = None
        self._predictions = None
        self._decisions = None
        self._remaining_budget = self.inspection_budget
        self._steps = 0
        self._elapsed_steps = 0
        self.max_episode_steps = self.pool_size * 2 + self.inspection_budget
        self._episode_done = False
        self._episode_reward = 0.0
        self._history = []
        self.reset(seed=seed)

    @staticmethod
    def _load_phase1(phase1_dir: str, split: str):
        import sys

        if phase1_dir not in sys.path:
            sys.path.insert(0, phase1_dir)
        try:
            from load_dataset import load_agent_view, load_xy

            data = load_xy("default")
            agent_df = load_agent_view()
        except Exception as exc:
            raise RuntimeError(
                f"Could not load Phase 1 dataset from {phase1_dir}: {exc}"
            ) from exc

        tag = "val" if split == "validation" else split
        X = np.asarray(data[f"X_{tag}"], dtype=np.float32)
        y = np.asarray(data[f"y_{tag}"], dtype=np.int64)
        case_ids = list(data[f"case_ids_{tag}"])
        names = list(data["feature_names"])

        if len(names) != 24:
            raise ValueError(
                f"Phase 1 recommended_default must contain 24 features, found {len(names)}"
            )
        if X.shape[0] != y.shape[0]:
            raise ValueError("Feature and label row counts do not match")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Labels must be binary (0/1)")

        metadata_map = agent_df.set_index("case_id").to_dict(orient="index")
        return names, X, y, case_ids, metadata_map

    def _get_action_mask(self) -> np.ndarray:
        """Boolean mask of valid actions for DQN masking (True = allowed)."""
        mask = np.zeros(self.action_space.n, dtype=bool)
        for slot in range(self.pool_size):
            if self._active[slot]:
                mask[slot * 3 : slot * 3 + 3] = True
        mask[-1] = True  # end_episode is always valid
        return mask

    def _observation(self):
        features = self._pool_X.reshape(-1).astype(np.float32)
        active = self._active.astype(np.float32)
        remaining = np.array(
            [self._remaining_budget / self.inspection_budget], dtype=np.float32
        )
        used = np.array(
            [self._steps / max(self.inspection_budget, 1)], dtype=np.float32
        )
        return np.concatenate(
            [features, active, remaining, np.clip(used, 0, 1)]
        ).astype(np.float32)

    def _get_info(self):
        return {
            "remaining_budget": int(self._remaining_budget),
            "decisions_made": int(self._steps),
            "active_candidates": int(self._active.sum()),
            "episode_candidates": int(self.pool_size),
            "action_mask": self._get_action_mask(),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        indices = self.np_random.choice(len(self.X), size=self.pool_size, replace=False)
        self._pool_X = self.X[indices].copy()
        self._pool_y = self.y[indices].copy()
        self._pool_case_ids = [self.case_ids[int(i)] for i in indices]
        self._active = np.ones(self.pool_size, dtype=bool)
        self._predictions = np.full(self.pool_size, -1, dtype=np.int8)
        self._decisions = np.full(self.pool_size, "pending", dtype=object)
        self._remaining_budget = self.inspection_budget
        self._steps = 0
        self._elapsed_steps = 0
        self.max_episode_steps = self.pool_size * 2 + self.inspection_budget
        self._episode_done = False
        self._episode_reward = 0.0
        self._history = []
        return self._observation(), self._get_info()

    def step(self, action):
        if self._episode_done:
            raise RuntimeError("Episode is finished; call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")

        action = int(action)
        self._elapsed_steps += 1
        reward = 0.0
        step_details = {}

        if action == self.pool_size * 3:
            pending_positive = int(np.sum((self._pool_y == 1) & self._active))
            reward -= 0.5 * pending_positive
            self._episode_done = True
            step_details = {
                "action": "end_episode",
                "missed_vulnerabilities": pending_positive,
                "reward": float(reward),
            }
            self._history.append(step_details)
        else:
            slot, decision = divmod(action, 3)
            cid = self._pool_case_ids[slot]
            meta = self.metadata_map.get(cid, {})

            if not self._active[slot]:
                reward = -0.5
                step_details = {
                    "slot": slot,
                    "case_id": cid,
                    "action": "already_handled",
                    "outcome": "INVALID",
                    "reward": float(reward),
                }
                self._history.append(step_details)
            else:
                truth = int(self._pool_y[slot])
                reward += self.rewards["cost"]
                if decision == 0:
                    prediction = 1
                    is_tp = truth == 1
                    reward += self.rewards["tp"] if is_tp else self.rewards["fp"]
                    outcome = "TP" if is_tp else "FP"
                    self._predictions[slot] = prediction
                    self._decisions[slot] = "classified_vulnerable"
                elif decision == 1:
                    prediction = 0
                    is_tn = truth == 0
                    reward += self.rewards["tn"] if is_tn else self.rewards["fn"]
                    outcome = "TN" if is_tn else "FN"
                    self._predictions[slot] = prediction
                    self._decisions[slot] = "classified_non_vulnerable"
                else:
                    reward += self.rewards["defer"]
                    outcome = "DEFERRED"
                    self._decisions[slot] = "deferred"

                self._active[slot] = False
                self._remaining_budget -= 1
                self._steps += 1

                step_details = {
                    "slot": slot,
                    "case_id": cid,
                    "vuln_type": meta.get("vuln_type", "N/A"),
                    "severity": meta.get("severity", "N/A"),
                    "cvss_score": meta.get("cvss_score", "N/A"),
                    "affected_component": meta.get("affected_component", "N/A"),
                    "action": str(self._decisions[slot]),
                    "outcome": outcome,
                    "reward": float(reward),
                }
                self._history.append(step_details)

        terminated = bool(
            self._remaining_budget <= 0 or not self._active.any() or self._episode_done
        )
        truncated = bool(not terminated and self._elapsed_steps >= self.max_episode_steps)
        if terminated or truncated:
            self._episode_done = True

        self._episode_reward += float(reward)
        info = self._get_info()
        info["episode_reward"] = float(self._episode_reward)
        info["history_length"] = len(self._history)
        info["step_details"] = step_details
        return self._observation(), float(reward), terminated, truncated, info

    def render(self):
        lines = [
            "INTELLIGENT HUNTING SIMULATOR (OFFLINE)",
            f"Split: {self.split} | Candidates: {self.pool_size} | Remaining budget: {self._remaining_budget}",
            f"Handled: {int((~self._active).sum())} | Active: {int(self._active.sum())}",
            "-" * 70,
        ]
        for i, status in enumerate(self._decisions):
            cid = self._pool_case_ids[i]
            meta = self.metadata_map.get(cid, {})
            vtype = meta.get("vuln_type", "Unknown")
            cvss = meta.get("cvss_score", "?")
            lines.append(
                f"Slot {i:02d} | {cid} | {vtype:<25} | CVSS {cvss} | -> {status}"
            )
        output = "\n".join(lines)
        if self.render_mode == "human":
            print(output)
            return None
        return output

    def close(self):
        pass

    def get_episode_summary(self):
        decided = self._predictions >= 0
        y_true = self._pool_y[decided]
        y_pred = self._predictions[decided]
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        return {
            "classified": int(decided.sum()),
            "deferred": int(np.sum(self._decisions == "deferred")),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an offline Intelligent Hunting episode")
    parser.add_argument("--phase1-dir", default=None)
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    env = CyberVulnerabilityEnv(
        phase1_dir=args.phase1_dir, split=args.split, render_mode="human", seed=args.seed
    )
    obs, info = env.reset(seed=args.seed)
    print("Observation shape:", obs.shape)
    done = False
    while not done:
        valid_actions = np.flatnonzero(info["action_mask"])
        action = int(env.np_random.choice(valid_actions))
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step detail: {info['step_details']}")
        done = terminated or truncated
    env.render()
    print("Evaluation-only summary:", env.get_episode_summary())
    env.close()