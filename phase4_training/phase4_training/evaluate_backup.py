
from __future__ import annotations

import sys
import json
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
    CHECKPOINTS_PATH,
    RESULTS_PATH,
    POOL_SIZE,
    INSPECTION_BUDGET,
)

sys.path.insert(0, str(AGENT_PATH.resolve()))
sys.path.insert(0, str(PHASE2_PATH.resolve()))

from agent import DQNAgent
from cyber_env import CyberVulnerabilityEnv


def main():

    NUM_EPISODES = 50
    model_path = CHECKPOINTS_PATH / "dqn_final.pt"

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
    )

    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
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

    # Evaluation only: no training or weight updates
    with torch.no_grad():

        for episode in range(NUM_EPISODES):

            state, info = env.reset(seed=1000 + episode)
            done = False

            while not done:

                action, _, _ = agent.select_action(
                    state,
                    info["action_mask"],
                    eval_mode=True,
                )

                state, reward, terminated, truncated, info = env.step(
                    action
                )

                total_reward += reward
                done = terminated or truncated

            summary = env.get_episode_summary()

            total_tp += summary["tp"]
            total_tn += summary["tn"]
            total_fp += summary["fp"]
            total_fn += summary["fn"]
            total_deferred += summary["deferred"]

    # Calculate metrics from aggregated confusion counts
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
        raise RuntimeError("No classified validation cases found.")

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    total_candidates = NUM_EPISODES * POOL_SIZE
    classified = total_tp + total_tn + total_fp + total_fn

    unhandled = (
        total_candidates - classified - total_deferred
    )

    results = {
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
        "average_episode_reward": total_reward / NUM_EPISODES,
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
        "metric_scope": (
            "Classified candidate exposures only. "
            "Repeated case IDs across episodes may occur."
        ),
    }

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_PATH / "evaluation_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nVALIDATION RESULTS")
    print("------------------")

    for key, value in results.items():
        print(f"{key}: {value}")

    print(f"\nSaved results to: {output_path}")

    env.close()


if __name__ == "__main__":
    main()
