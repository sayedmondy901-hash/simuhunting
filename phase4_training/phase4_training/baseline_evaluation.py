
from __future__ import annotations

import sys
import json
import random
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from training_config import (
    PHASE1_PATH,
    PHASE2_PATH,
    RESULTS_PATH,
    POOL_SIZE,
    INSPECTION_BUDGET,
)

sys.path.insert(0, str(PHASE2_PATH.resolve()))

from cyber_env import CyberVulnerabilityEnv


NUM_EPISODES =  250
SEED_START = 2000
CVSS_THRESHOLD = 7.0


def calculate_metrics(tp, tn, fp, fn, total):
    classified = tp + tn + fp + fn

    y_true = [1] * (tp + fn) + [0] * (tn + fp)
    y_pred = [1] * tp + [0] * fn + [1] * fp + [0] * tn

    return {
        "classified": classified,
        "uninspected": total - classified,
        "coverage": classified / total if total else 0.0,
        "accuracy": accuracy_score(y_true, y_pred) if classified else 0.0,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def run_baseline(method):
    env = CyberVulnerabilityEnv(
        phase1_dir=str(PHASE1_PATH),
        split="validation",
        pool_size=POOL_SIZE,
        inspection_budget=INSPECTION_BUDGET,
        seed=42,
    )

    totals = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    total_reward = 0.0

    for episode in range(NUM_EPISODES):
        seed = SEED_START + episode
        _, info = env.reset(seed=seed)

        rng = random.Random(seed)

        if method == "random":
            selected_slots = rng.sample(
                range(POOL_SIZE), INSPECTION_BUDGET
            )

        elif method == "cvss":
            def cvss_value(slot):
                case_id = env._pool_case_ids[slot]
                metadata = env.metadata_map.get(case_id, {})
                try:
                    return float(metadata.get("cvss_score", 0))
                except (TypeError, ValueError):
                    return 0.0

            selected_slots = sorted(
                range(POOL_SIZE),
                key=cvss_value,
                reverse=True,
            )[:INSPECTION_BUDGET]

        else:
            raise ValueError("Unknown baseline method")

        for slot in selected_slots:
            if method == "random":
                decision = rng.choice([0, 1])
            else:
                decision = 0 if cvss_value(slot) >= CVSS_THRESHOLD else 1

            action = slot * 3 + decision

            _, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        summary = env.get_episode_summary()

        for key in totals:
            totals[key] += summary[key]

    env.close()

    total_candidates = NUM_EPISODES * POOL_SIZE
    metrics = calculate_metrics(
        totals["tp"],
        totals["tn"],
        totals["fp"],
        totals["fn"],
        total_candidates,
    )

    metrics["counts"] = {
        key.upper(): value for key, value in totals.items()
    }
    metrics["average_episode_reward"] = total_reward / NUM_EPISODES

    return metrics


def main():
    random_results = run_baseline("random")
    cvss_results = run_baseline("cvss")

    results = {
        "episodes": NUM_EPISODES,
        "pool_size": POOL_SIZE,
        "inspection_budget": INSPECTION_BUDGET,
        "cvss_threshold": CVSS_THRESHOLD,
        "random_baseline": random_results,
        "cvss_baseline": cvss_results,
        "note": (
            "CVSS measures severity, not vulnerability ground-truth. "
            "The threshold is an experimental classification rule."
        ),
    }

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_PATH / "baseline_results.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nBASELINE COMPARISON")
    print("-------------------")

    for name, metrics in [
        ("RANDOM", random_results),
        ("CVSS", cvss_results),
    ]:
        print(f"\n{name} BASELINE")
        for key, value in metrics.items():
            print(f"{key}: {value}")

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
