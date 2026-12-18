
from __future__ import annotations

import argparse
import csv
import random
import sys

import numpy as np
import torch

from training_config import (
    AGENT_PATH,
    PHASE1_PATH,
    PHASE2_PATH,
    RESULTS_PATH,
    CHECKPOINTS_PATH,
    SEED,
    NUM_EPISODES,
    POOL_SIZE,
    INSPECTION_BUDGET,
    LEARNING_RATE,
    GAMMA,
    BATCH_SIZE,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY,
    TARGET_UPDATE_FREQ,
    SAVE_EVERY,
    FALSE_POSITIVE_PENALTY,
    FALSE_NEGATIVE_PENALTY,
    TRUE_POSITIVE_REWARD,
    TRUE_NEGATIVE_REWARD,
    DEFER_PENALTY,
    DECISION_COST,
)


# Add project folders to Python path
sys.path.insert(0, str(AGENT_PATH.resolve()))
sys.path.insert(0, str(PHASE2_PATH.resolve()))

from agent import DQNAgent
from cyber_env import CyberVulnerabilityEnv


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(
        description="Train the DQN vulnerability hunting agent."
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=NUM_EPISODES,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Optional maximum number of environment steps.",
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be greater than 0")

    if (
        args.total_timesteps is not None
        and args.total_timesteps <= 0
    ):
        parser.error("--total-timesteps must be greater than 0")

    set_seed(args.seed)

    # Check required project folders
    if not AGENT_PATH.exists():
        raise FileNotFoundError(
            f"Agent folder not found: {AGENT_PATH}"
        )

    if not PHASE2_PATH.exists():
        raise FileNotFoundError(
            f"Environment folder not found: {PHASE2_PATH}"
        )

    if not PHASE1_PATH.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {PHASE1_PATH}"
        )

    # Create output folders
    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_PATH.mkdir(parents=True, exist_ok=True)

    # Training environment: train split only
    env = CyberVulnerabilityEnv(
        phase1_dir=str(PHASE1_PATH),
        split="train",
        pool_size=POOL_SIZE,
        inspection_budget=INSPECTION_BUDGET,
        seed=args.seed,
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

        log_path = RESULTS_PATH / "training_log.csv"

        total_timesteps = 0

        with open(
            log_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "episode",
                "timesteps",
                "reward",
                "epsilon",
                "loss",
                "total_cases",
                "classified",
                "correct_classifications",
                "deferred",
                "uninspected",
                "tp",
                "tn",
                "fp",
                "fn",
            ])

            print("Starting DQN training...")
            print(f"Episodes: {args.episodes}")
            print(f"Device: {agent.device}")
            print("Training split: train")

            for episode in range(1, args.episodes + 1):

                state, info = env.reset(
                    seed=args.seed + episode
                )

                done = False
                episode_losses = []

                while not done:

                    action, q_value, confidence = (
                        agent.select_action(
                            state,
                            info["action_mask"],
                            eval_mode=False,
                        )
                    )

                    (
                        next_state,
                        reward,
                        terminated,
                        truncated,
                        next_info,
                    ) = env.step(action)

                    total_timesteps += 1
                    done = terminated or truncated

                    # Store experience
                    agent.memory.push(
                        state,
                        action,
                        reward,
                        next_state,
                        done,
                        next_info["action_mask"],
                    )

                    # Update DQN
                    loss = agent.update()

                    if loss is not None:
                        episode_losses.append(loss)

                    state = next_state
                    info = next_info

                # Episode summary
                summary = env.get_episode_summary()

                classified = summary["classified"]
                deferred = summary["deferred"]

                correct_classifications = (
                    summary["tp"] + summary["tn"]
                )

                uninspected = max(
                    0,
                    POOL_SIZE - classified - deferred,
                )

                total_reward = info["episode_reward"]

                average_loss = (
                    float(np.mean(episode_losses))
                    if episode_losses
                    else 0.0
                )

                agent.decay_epsilon()

                # Save episode metrics
                writer.writerow([
                    episode,
                    total_timesteps,
                    total_reward,
                    agent.epsilon,
                    average_loss,
                    POOL_SIZE,
                    classified,
                    correct_classifications,
                    deferred,
                    uninspected,
                    summary["tp"],
                    summary["tn"],
                    summary["fp"],
                    summary["fn"],
                ])

                file.flush()

                print(
                    f"Episode {episode}/{args.episodes} | "
                    f"Timesteps: {total_timesteps} | "
                    f"Reward: {total_reward:.2f} | "
                    f"Loss: {average_loss:.4f} | "
                    f"Epsilon: {agent.epsilon:.3f} | "
                    f"TP: {summary['tp']} | "
                    f"TN: {summary['tn']} | "
                    f"FP: {summary['fp']} | "
                    f"FN: {summary['fn']}"
                )

                # Save periodic checkpoint
                if episode % SAVE_EVERY == 0:
                    checkpoint = (
                        CHECKPOINTS_PATH
                        / f"dqn_episode_{episode}.pt"
                    )

                    agent.save(str(checkpoint))

                    print(
                        f"Checkpoint saved: {checkpoint}"
                    )

                # Stop after completing the current episode
                if (
                    args.total_timesteps is not None
                    and total_timesteps >= args.total_timesteps
                ):
                    print(
                        "Reached timestep limit: "
                        f"{total_timesteps}"
                    )
                    break

        # Save final model
        final_path = CHECKPOINTS_PATH / "dqn_final.pt"
        agent.save(str(final_path))

        print("\nTraining completed.")
        print(f"Total timesteps: {total_timesteps}")
        print(f"Training log: {log_path}")
        print(f"Final model: {final_path}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
