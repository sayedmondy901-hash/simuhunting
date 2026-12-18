from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Project paths: this file belongs in phase5_testing/evaluation/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "phase5_testing" / "config"
AGENT_PATH = PROJECT_ROOT / "AI_AGENT"
PHASE2_PATH = (
    PROJECT_ROOT / "intelligent_hunting_1,2" / "phase2_environment"
)

sys.path.insert(0, str(CONFIG_PATH))
sys.path.insert(0, str(AGENT_PATH))
sys.path.insert(0, str(PHASE2_PATH))

from evaluation_config import (
    CHECKPOINT_PATH,
    PHASE1_PATH,
    POOL_SIZE,
    SEEDS,
    RESULTS_PATH,
    PLOTS_PATH,
    CVSS_THRESHOLD,
)
from cyber_env import CyberVulnerabilityEnv
from agent import DQNAgent


# Keep this experiment separate from the original evaluation outputs.
BUDGETS = [2, 5, 8, 10]
OUTPUT_RESULTS = RESULTS_PATH / "budget_analysis"
OUTPUT_PLOTS = PLOTS_PATH / "budget_analysis"

OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUTPUT_PLOTS.mkdir(parents=True, exist_ok=True)

ENV_REWARD_SETTINGS = {
    "false_positive_penalty": -2.5,
    "false_negative_penalty": -3.0,
    "true_positive_reward": 2.5,
    "true_negative_reward": 2.5,
    "defer_penalty": -0.15,
    "decision_cost": -0.05,
}


def create_env(seed: int, budget: int):
    """Create a fresh test environment for a specified inspection budget."""
    if not 1 <= budget <= POOL_SIZE:
        raise ValueError(
            f"Budget must be between 1 and POOL_SIZE ({POOL_SIZE}); got {budget}"
        )

    return CyberVulnerabilityEnv(
        phase1_dir=str(PHASE1_PATH),
        split="test",
        pool_size=POOL_SIZE,
        inspection_budget=budget,
        seed=seed,
        **ENV_REWARD_SETTINGS,
    )


def run_random_baseline(env, seed: int):
    rng = np.random.default_rng(seed)
    state, info = env.reset(seed=seed)
    done = False

    while not done:
        active_slots = np.flatnonzero(env._active)
        if len(active_slots) == 0:
            break

        slot = int(rng.choice(active_slots))
        # Environment convention: 0 = predict Vulnerable, 1 = predict Non-vulnerable.
        decision = int(rng.integers(0, 2))
        action = slot * 3 + decision

        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    return env.get_episode_summary()


def run_fixed_priority_baseline(env, seed: int, budget: int):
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

    for slot in ranked_slots[:budget]:
        metadata = env.metadata_map.get(env._pool_case_ids[slot], {})
        cvss_score = float(metadata.get("cvss_score", 0))

        decision = 0 if cvss_score >= CVSS_THRESHOLD else 1
        action = slot * 3 + decision

        state, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    return env.get_episode_summary()


def run_dqn_agent(env, agent, seed: int, budget: int):
    state, info = env.reset(seed=seed)
    done = False
    action_steps = 0

    while not done:
        action, q_value, confidence = agent.select_action(
            state,
            info["action_mask"],
            eval_mode=True,
        )
        state, reward, terminated, truncated, info = env.step(action)
        action_steps += 1
        done = terminated or truncated

    result = env.get_episode_summary()

    # Read episode history only after decisions are complete, for audit purposes.
    case_details = [
        {"seed": seed, "inspection_budget": budget, **record}
        for record in env._history
        if record.get("outcome") in ("TP", "TN", "FP", "FN", "DEFERRED")
    ]

    return result, action_steps, case_details


def get_episode_case_ids(env):
    return list(env._pool_case_ids)


def calculate_metrics(result):
    tp = int(result["tp"])
    tn = int(result["tn"])
    fp = int(result["fp"])
    fn = int(result["fn"])

    classified = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / classified if classified else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    deferred = int(result["deferred"])
    total_inspections = classified + deferred

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "fpr": fpr,
        "fnr": fnr,
        "detection_rate": recall,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "classified": classified,
        "deferred": deferred,
        "total_inspections": total_inspections,
    }


def save_plots(summary_df):
    """Plot mean metrics against budget; error bars show seed-to-seed SD."""
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-score"),
    ]

    for metric, label in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in ["Random", "Fixed-priority", "DQN"]:
            subset = summary_df[summary_df["method"] == method].sort_values(
                "inspection_budget"
            )
            ax.errorbar(
                subset["inspection_budget"],
                subset[f"{metric}_mean"],
                yerr=subset[f"{metric}_std"].fillna(0),
                marker="o",
                capsize=4,
                label=method,
            )

        ax.set_title(f"{label} vs Inspection Budget")
        ax.set_xlabel("Inspection budget (cases per pool of 10)")
        ax.set_ylabel(label)
        ax.set_xticks(BUDGETS)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_PLOTS / f"{metric}_vs_budget.png", dpi=200)
        plt.close(fig)

    # Inspection counts are operational-efficiency measures, not classification scores.
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in ["Random", "Fixed-priority", "DQN"]:
        subset = summary_df[summary_df["method"] == method].sort_values(
            "inspection_budget"
        )
        ax.errorbar(
            subset["inspection_budget"],
            subset["total_inspections_mean"],
            yerr=subset["total_inspections_std"].fillna(0),
            marker="o",
            capsize=4,
            label=method,
        )

    ax.plot(BUDGETS, BUDGETS, linestyle="--", label="Budget limit")
    ax.set_title("Actual Inspections vs Inspection Budget")
    ax.set_xlabel("Inspection budget (cases per pool of 10)")
    ax.set_ylabel("Mean inspections per episode")
    ax.set_xticks(BUDGETS)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOTS / "inspections_vs_budget.png", dpi=200)
    plt.close(fig)


def main():
    print("=" * 68)
    print("PHASE 5 - INSPECTION BUDGET ANALYSIS")
    print("=" * 68)
    print("Test split only | no training or checkpoint updates")
    print("Pool size:", POOL_SIZE)
    print("Budgets:", BUDGETS)
    print("Seeds:", SEEDS)

    if max(BUDGETS) > POOL_SIZE:
        raise ValueError("Every inspection budget must be <= POOL_SIZE.")

    # Load the trained checkpoint once. The agent remains in evaluation mode.
    initial_env = create_env(SEEDS[0], BUDGETS[0])
    try:
        agent = DQNAgent(
            state_dim=initial_env.observation_space.shape[0],
            action_dim=initial_env.action_space.n,
        )
        agent.load(str(CHECKPOINT_PATH))
        print("\nCheckpoint loaded:", CHECKPOINT_PATH)
        print("Agent device:", agent.device)
    finally:
        initial_env.close()

    all_rows = []
    all_dqn_details = []

    for budget in BUDGETS:
        print(f"\n{'=' * 68}\nInspection budget: {budget}/{POOL_SIZE}\n{'=' * 68}")

        for seed in SEEDS:
            random_env = create_env(seed, budget)
            fixed_env = create_env(seed, budget)
            dqn_env = create_env(seed, budget)

            try:
                random_result = run_random_baseline(random_env, seed)
                fixed_result = run_fixed_priority_baseline(
                    fixed_env, seed, budget
                )
                dqn_result, dqn_action_steps, dqn_details = run_dqn_agent(
                    dqn_env, agent, seed, budget
                )

                random_ids = get_episode_case_ids(random_env)
                fixed_ids = get_episode_case_ids(fixed_env)
                dqn_ids = get_episode_case_ids(dqn_env)

                if not (random_ids == fixed_ids == dqn_ids):
                    raise RuntimeError(
                        f"Candidate pool mismatch at budget={budget}, seed={seed}"
                    )

                all_dqn_details.extend(dqn_details)

                methods = {
                    "Random": random_result,
                    "Fixed-priority": fixed_result,
                    "DQN": dqn_result,
                }

                for method_name, result in methods.items():
                    metrics = calculate_metrics(result)
                    all_rows.append({
                        "inspection_budget": budget,
                        "pool_size": POOL_SIZE,
                        "seed": seed,
                        "method": method_name,
                        **metrics,
                    })

                print(
                    f"Seed {seed}: same candidate pool verified; "
                    f"DQN inspections={calculate_metrics(dqn_result)['total_inspections']}"
                )

            finally:
                random_env.close()
                fixed_env.close()
                dqn_env.close()

    detailed_df = pd.DataFrame(all_rows)
    detailed_path = OUTPUT_RESULTS / "budget_analysis_detailed_results.csv"
    detailed_df.to_csv(detailed_path, index=False)

    detail_path = OUTPUT_RESULTS / "budget_analysis_dqn_case_details.csv"
    pd.DataFrame(all_dqn_details).to_csv(detail_path, index=False)

    metric_columns = [
        "accuracy", "precision", "recall", "f1_score",
        "fpr", "fnr", "detection_rate", "total_inspections",
    ]

    summary_df = (
        detailed_df
        .groupby(["inspection_budget", "method"])[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_df.columns = [
        "_".join(str(part) for part in col if part).rstrip("_")
        if isinstance(col, tuple) else col
        for col in summary_df.columns
    ]
    summary_df = summary_df.round(4)

    summary_path = OUTPUT_RESULTS / "budget_analysis_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    save_plots(summary_df)

    print("\n" + "=" * 68)
    print("BUDGET ANALYSIS SUMMARY")
    print("=" * 68)
    print(summary_df.to_string(index=False))
    print("\nSaved detailed results:", detailed_path)
    print("Saved summary:", summary_path)
    print("Saved DQN case details:", detail_path)
    print("Saved plots in:", OUTPUT_PLOTS)
    print("\nBudget analysis completed successfully.")


if __name__ == "__main__":
    main()
