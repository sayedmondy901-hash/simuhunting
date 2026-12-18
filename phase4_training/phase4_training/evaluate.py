
from __future__ import annotations

import sys
import json
from pathlib import Path
from collections import Counter

import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from training_config import (
    AGENT_PATH,
    PHASE1_PATH,
    PHASE2_PATH,
    RESULTS_PATH,
    CHECKPOINTS_PATH,
    POOL_SIZE,
    INSPECTION_BUDGET,
    LEARNING_RATE,
    GAMMA,
    BATCH_SIZE,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY,
    TARGET_UPDATE_FREQ,
    FALSE_POSITIVE_PENALTY,
    FALSE_NEGATIVE_PENALTY,
    TRUE_POSITIVE_REWARD,
    TRUE_NEGATIVE_REWARD,
    DEFER_PENALTY,
    DECISION_COST,
)

sys.path.insert(0, str(AGENT_PATH.resolve()))
sys.path.insert(0, str(PHASE2_PATH.resolve()))

from agent import DQNAgent
from cyber_env import CyberVulnerabilityEnv


def main():

    NUM_EPISODES = 250

    # Evaluate the best checkpoint found
    model_path = (
        CHECKPOINTS_PATH
        / "dqn_episode_400.pt"
    )

    # Save results in a new file
    output_path = (
        RESULTS_PATH
        / "evaluation_checkpoint400.json"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    env = CyberVulnerabilityEnv(
        phase1_dir=str(PHASE1_PATH),
        split="validation",
        pool_size=POOL_SIZE,
        inspection_budget=INSPECTION_BUDGET,
        seed=42,
        false_positive_penalty=FALSE_POSITIVE_PENALTY,
        false_negative_penalty=FALSE_NEGATIVE_PENALTY,
        true_positive_reward=TRUE_POSITIVE_REWARD,
        true_negative_reward=TRUE_NEGATIVE_REWARD,
        defer_penalty=DEFER_PENALTY,
        decision_cost=DECISION_COST,
    )

    try:

        agent = DQNAgent(
            state_dim=env.observation_space.shape[0],
            action_dim=env.action_space.n,
            lr=LEARNING_RATE,
            gamma=GAMMA,
            epsilon_start=EPSILON_START,
            epsilon_end=EPSILON_END,
            epsilon_decay=EPSILON_DECAY,
            batch_size=BATCH_SIZE,
            target_update_freq=TARGET_UPDATE_FREQ,
        )

        agent.load(str(model_path))
        agent.policy_net.eval()
        agent.target_net.eval()

        total_tp = 0
        total_tn = 0
        total_fp = 0
        total_fn = 0
        total_deferred = 0
        total_reward = 0.0

        action_counts = Counter()

        with torch.no_grad():

            for episode in range(NUM_EPISODES):

                state, info = env.reset(
                    seed=2000 + episode
                )

                done = False

                while not done:

                    action, _, _ = agent.select_action(
                        state,
                        info["action_mask"],
                        eval_mode=True,
                    )

                    (
                        state,
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = env.step(action)

                    total_reward += reward
                    done = terminated or truncated

                    step_details = info.get(
                        "step_details", {}
                    )

                    action_name = step_details.get(
                        "action", "unknown"
                    )

                    action_counts[action_name] += 1

                summary = env.get_episode_summary()

                total_tp += summary["tp"]
                total_tn += summary["tn"]
                total_fp += summary["fp"]
                total_fn += summary["fn"]
                total_deferred += summary["deferred"]

        y_true = (
            [1] * total_tp
            + [0] * total_tn
            + [0] * total_fp
            + [1] * total_fn
        )

        y_pred = (
            [1] * total_tp
            + [0] * total_tn
            + [1] * total_fp
            + [0] * total_fn
        )

        if not y_true:
            raise RuntimeError(
                "No classified validation cases found."
            )

        accuracy = accuracy_score(y_true, y_pred)

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0,
        )

        total_candidates = NUM_EPISODES * POOL_SIZE

        classified = (
            total_tp + total_tn + total_fp + total_fn
        )

        unhandled = max(
            0,
            total_candidates - classified - total_deferred,
        )

        total_slot_actions = sum(
            count
            for name, count in action_counts.items()
            if name != "end_episode"
        )

        action_percentages = {
            name: (
                count / total_slot_actions * 100
                if total_slot_actions else 0.0
            )
            for name, count in action_counts.items()
            if name != "end_episode"
        }

        results = {
            "checkpoint": "dqn_episode_400.pt",
            "episodes": NUM_EPISODES,
            "total_candidate_exposures": total_candidates,
            "classified": classified,
            "deferred": total_deferred,
            "uninspected": unhandled,
            "coverage": classified / total_candidates,
            "defer_rate": total_deferred / total_candidates,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "average_episode_reward": (
                total_reward / NUM_EPISODES
            ),
            "confusion_matrix": [
                [total_tn, total_fp],
                [total_fn, total_tp],
            ],
            "counts": {
                "TP": total_tp,
                "TN": total_tn,
                "FP": total_fp,
                "FN": total_fn,
            },
            "action_counts": dict(action_counts),
            "action_percentages": action_percentages,
            "metric_scope": (
                "Classification metrics use classified candidate "
                "exposures only. Repeated case IDs across episodes "
                "may occur."
            ),
        }

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(results, file, indent=4)

        print("\nCHECKPOINT 400 VALIDATION RESULTS")
        print("--------------------------------")

        print(f"Model: {model_path}")

        for key, value in results.items():
            print(f"{key}: {value}")

        print(f"\nSaved results to: {output_path.resolve()}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
