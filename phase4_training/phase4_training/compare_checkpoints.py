
from __future__ import annotations

import sys
import json
from pathlib import Path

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


def evaluate_checkpoint(env, checkpoint_path):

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

    agent.load(str(checkpoint_path))
    agent.policy_net.eval()
    agent.target_net.eval()

    total_tp = 0
    total_tn = 0
    total_fp = 0
    total_fn = 0
    total_deferred = 0
    total_reward = 0.0

    NUM_EPISODES = 250

    with torch.no_grad():

        for episode in range(NUM_EPISODES):

            state, info = env.reset(seed=2000 + episode)
            done = False

            while not done:

                action, _, _ = agent.select_action(
                    state,
                    info["action_mask"],
                    eval_mode=True,
                )

                state, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                done = terminated or truncated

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
            f"No classified cases for {checkpoint_path.name}"
        )

    return {
        "checkpoint": checkpoint_path.name,
        "episodes_trained": int(
            checkpoint_path.stem.replace("dqn_episode_", "")
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "average_episode_reward": float(
            total_reward / NUM_EPISODES
        ),
        "classified": len(y_true),
        "deferred": total_deferred,
        "counts": {
            "TP": total_tp,
            "TN": total_tn,
            "FP": total_fp,
            "FN": total_fn,
        },
    }


def main():

    checkpoint_files = sorted(
        CHECKPOINTS_PATH.glob("dqn_episode_*.pt"),
        key=lambda path: int(
            path.stem.replace("dqn_episode_", "")
        ),
    )

    if not checkpoint_files:
        raise FileNotFoundError(
            f"No checkpoints found in {CHECKPOINTS_PATH}"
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

    results = []

    try:

        print("Starting checkpoint comparison...")
        print(f"Checkpoints found: {len(checkpoint_files)}")
        print("Validation episodes: 250")

        for index, checkpoint_path in enumerate(
            checkpoint_files, start=1
        ):

            print(
                f"\n[{index}/{len(checkpoint_files)}] "
                f"Evaluating {checkpoint_path.name}"
            )

            result = evaluate_checkpoint(
                env,
                checkpoint_path,
            )

            results.append(result)

            print(
                f"Accuracy: {result['accuracy'] * 100:.2f}% | "
                f"F1: {result['f1_score'] * 100:.2f}% | "
                f"Recall: {result['recall'] * 100:.2f}%"
            )

    finally:
        env.close()

    best_accuracy = max(
        results,
        key=lambda item: item["accuracy"],
    )

    best_f1 = max(
        results,
        key=lambda item: item["f1_score"],
    )

    output = {
        "validation_episodes": 250,
        "number_of_checkpoints": len(results),
        "results": results,
        "best_accuracy_checkpoint": best_accuracy,
        "best_f1_checkpoint": best_f1,
        "metric_scope": (
            "Classification metrics use classified candidate "
            "exposures only."
        ),
    }

    output_path = RESULTS_PATH / "checkpoint_comparison.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nCOMPARISON COMPLETED")
    print("--------------------")

    print(
        "Best Accuracy:",
        best_accuracy["checkpoint"],
        f"{best_accuracy['accuracy'] * 100:.2f}%",
    )

    print(
        "Best F1:",
        best_f1["checkpoint"],
        f"{best_f1['f1_score'] * 100:.2f}%",
    )

    print(f"\nResults saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
