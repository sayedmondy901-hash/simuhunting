
from __future__ import annotations

import sys
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "phase5_testing" / "config"
AGENT_PATH = PROJECT_ROOT / "AI_AGENT"
PHASE2_PATH = (
    PROJECT_ROOT
    / "intelligent_hunting_1,2"
    / "phase2_environment"
)

# Add folders before importing project modules
sys.path.insert(0, str(CONFIG_PATH))
sys.path.insert(0, str(AGENT_PATH))
sys.path.insert(0, str(PHASE2_PATH))

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from evaluation_config import (
    CHECKPOINT_PATH,
    PHASE1_PATH,
    POOL_SIZE,
    INSPECTION_BUDGET,
    SEEDS,
    RESULTS_PATH,
    PLOTS_PATH,
    REPORTS_PATH,
    CVSS_THRESHOLD,
)

from cyber_env import CyberVulnerabilityEnv
from agent import DQNAgent


# ---------------------------------
# Environment settings
# ---------------------------------

ENV_REWARD_SETTINGS = {
    "false_positive_penalty": -2.5,
    "false_negative_penalty": -3.0,
    "true_positive_reward": 2.5,
    "true_negative_reward": 2.5,
    "defer_penalty": -0.15,
    "decision_cost": -0.05,
}


def create_env(seed):
    """Create a fresh evaluation environment."""

    return CyberVulnerabilityEnv(
        phase1_dir=str(PHASE1_PATH),
        split="test",
        pool_size=POOL_SIZE,
        inspection_budget=INSPECTION_BUDGET,
        seed=seed,
        **ENV_REWARD_SETTINGS,
    )


# ---------------------------------
# 1. Random Baseline
# ---------------------------------

def run_random_baseline(env, seed):

    rng = np.random.default_rng(seed)

    state, info = env.reset(seed=seed)
    done = False

    while not done:

        active_slots = np.flatnonzero(env._active)

        if len(active_slots) == 0:
            break

        slot = int(rng.choice(active_slots))

        # 0 = Vulnerable
        # 1 = Non-vulnerable
        decision = int(rng.integers(0, 2))

        action = slot * 3 + decision

        state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

    return env.get_episode_summary()


# ---------------------------------
# 2. Fixed-priority Baseline
# ---------------------------------

def run_fixed_priority_baseline(env, seed):

    state, info = env.reset(seed=seed)

    ranked_slots = sorted(
        range(env.pool_size),
        key=lambda slot: (
            float(
                env.metadata_map.get(
                    env._pool_case_ids[slot], {}
                ).get("cvss_score", 0)
            ),
            env._pool_case_ids[slot],
        ),
        reverse=True,
    )

    done = False

    for slot in ranked_slots[:INSPECTION_BUDGET]:

        metadata = env.metadata_map.get(
            env._pool_case_ids[slot], {}
        )

        cvss_score = float(metadata.get("cvss_score", 0))

        # 0 = Vulnerable
        # 1 = Non-vulnerable
        decision = (
            0 if cvss_score >= CVSS_THRESHOLD else 1
        )

        action = slot * 3 + decision

        state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        if done:
            break

    return env.get_episode_summary()


# ---------------------------------
# 3. Trained DQN Agent
# ---------------------------------


def run_dqn_agent(env, agent, seed):

    state, info = env.reset(seed=seed)

    done = False
    decisions = 0

    while not done:

        action, q_value, confidence = agent.select_action(
            state,
            info["action_mask"],
            eval_mode=True,
        )

        state, reward, terminated, truncated, info = env.step(action)

        decisions += 1
        done = terminated or truncated

    result = env.get_episode_summary()

    # Save case-level decisions for post-evaluation analysis only
    case_details = [
        {
            "seed": seed,
            **record
        }
        for record in env._history
        if record.get("outcome") in ("TP", "TN", "FP", "FN", "DEFERRED")
    ]

    return result, decisions, case_details


# ---------------------------------
# Case ID verification
# ---------------------------------

def get_episode_case_ids(env):

    return list(env._pool_case_ids)


# ---------------------------------
# Calculate evaluation metrics
# ---------------------------------

def calculate_metrics(result):

    tp = result["tp"]
    tn = result["tn"]
    fp = result["fp"]
    fn = result["fn"]

    classified = tp + tn + fp + fn

    accuracy = (
        (tp + tn) / classified
        if classified > 0 else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0.0
    )

    fnr = (
        fn / (fn + tp)
        if (fn + tp) > 0 else 0.0
    )

    detection_rate = recall

    total_inspections = (
        result["classified"] + result["deferred"]
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "fpr": fpr,
        "fnr": fnr,
        "detection_rate": detection_rate,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "classified": result["classified"],
        "deferred": result["deferred"],
        "total_inspections": total_inspections,
    }


# ---------------------------------
# Main Evaluation
# ---------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("PHASE 5 - MULTI-SEED EVALUATION")
    print("=" * 60)

    # Load trained agent once
    initial_env = create_env(seed=SEEDS[0])

    try:

        agent = DQNAgent(
            state_dim=initial_env.observation_space.shape[0],
            action_dim=initial_env.action_space.n,
        )

        agent.load(str(CHECKPOINT_PATH))

        print("\nCheckpoint loaded successfully")
        print("Agent device:", agent.device)
        print("Evaluation split: test")
        print("Seeds:", SEEDS)

    finally:
        initial_env.close()

    all_results = []
    all_dqn_case_details = []

    # ---------------------------------
    # Run all methods for every seed
    # ---------------------------------

    for seed in SEEDS:

        print("\n" + "=" * 60)
        print(f"Evaluating Seed: {seed}")
        print("=" * 60)

        # Create independent environments
        random_env = create_env(seed)
        fixed_env = create_env(seed)
        dqn_env = create_env(seed)

        try:

            # Random baseline
            random_result = run_random_baseline(
                random_env, seed
            )
            random_ids = get_episode_case_ids(random_env)

            # Fixed-priority baseline
            fixed_result = run_fixed_priority_baseline(
                fixed_env, seed
            )
            fixed_ids = get_episode_case_ids(fixed_env)

            # DQN agent
            dqn_result, dqn_decisions, dqn_case_details = run_dqn_agent(
                dqn_env, agent, seed
            )

            all_dqn_case_details.extend(dqn_case_details)
            dqn_ids = get_episode_case_ids(dqn_env)

            # Verify identical candidate pools
            same_cases = (
                random_ids == fixed_ids == dqn_ids
            )

            print("Same candidate pool:", same_cases)

            if not same_cases:
                raise RuntimeError(
                    f"Candidate pool mismatch for seed {seed}"
                )

            # Store metrics
            methods = {
                "Random": random_result,
                "Fixed-priority": fixed_result,
                "DQN": dqn_result,
            }

            for method_name, result in methods.items():

                metrics = calculate_metrics(result)

                row = {
                    "seed": seed,
                    "method": method_name,
                    **metrics,
                }

                all_results.append(row)

                print(f"\n{method_name}")
                print(metrics)

            print("\nDQN decisions:", dqn_decisions)

        finally:

            random_env.close()
            fixed_env.close()
            dqn_env.close()

    # ---------------------------------
    # Save detailed results
    # ---------------------------------

    results_df = pd.DataFrame(all_results)

    detailed_path = (
        RESULTS_PATH / "multi_seed_detailed_results.csv"
    )

    results_df.to_csv(
        detailed_path,
        index=False,
    )
        # ---------------------------------
    # Save DQN case-level details
    # ---------------------------------

    case_details_df = pd.DataFrame(all_dqn_case_details)

    case_details_path = (
        RESULTS_PATH / "dqn_test_case_details.csv"
    )

    case_details_df.to_csv(
        case_details_path,
        index=False,
    )

    print("\nDQN case-level details saved:")
    print(case_details_path)

    print("\nDetailed results saved:")
    print(detailed_path)

    # ---------------------------------
    # Calculate mean and standard deviation
    # ---------------------------------

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "fpr",
        "fnr",
        "detection_rate",
        "total_inspections",
    ]

    summary_df = (
        results_df
        .groupby("method")[metric_columns]
        .agg(["mean", "std"])
        .round(4)
    )

    summary_path = (
        RESULTS_PATH / "multi_seed_summary.csv"
    )

    summary_df.to_csv(summary_path)

    print("\n" + "=" * 60)
    print("MULTI-SEED EVALUATION SUMMARY")
    print("=" * 60)

    print(summary_df)

    print("\nSummary saved:")
    print(summary_path)

    print("\nPhase 5 multi-seed evaluation completed.")
