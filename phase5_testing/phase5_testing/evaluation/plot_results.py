
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------
# Project paths
# ---------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_PATH = PROJECT_ROOT / "phase5_testing" / "results"
PLOTS_PATH = PROJECT_ROOT / "phase5_testing" / "plots"

PLOTS_PATH.mkdir(parents=True, exist_ok=True)


# ---------------------------------
# Load evaluation results
# ---------------------------------

input_file = RESULTS_PATH / "multi_seed_detailed_results.csv"

if not input_file.exists():
    raise FileNotFoundError(
        f"Results file not found: {input_file}"
    )

df = pd.read_csv(input_file)

print("Test results loaded successfully")
print("Number of records:", len(df))


# ---------------------------------
# Calculate mean and standard deviation
# ---------------------------------

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
]

summary = (
    df.groupby("method")[metrics]
    .agg(["mean", "std"])
)


# ---------------------------------
# Plot 1: Performance comparison
# ---------------------------------

methods = ["Random", "Fixed-priority", "DQN"]

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(metrics))
width = 0.25

for i, method in enumerate(methods):

    means = [
        summary.loc[method, (metric, "mean")]
        for metric in metrics
    ]

    stds = [
        summary.loc[method, (metric, "std")]
        for metric in metrics
    ]

    ax.bar(
        x + (i - 1) * width,
        means,
        width,
        yerr=stds,
        capsize=4,
        label=method,
    )

ax.set_xlabel("Evaluation Metrics")
ax.set_ylabel("Score")
ax.set_title("Test Performance Comparison")

ax.set_xticks(x)
ax.set_xticklabels(
    ["Accuracy", "Precision", "Recall", "F1-score"]
)

ax.set_ylim(0, 1.15)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_file = PLOTS_PATH / "test_performance_comparison.png"

plt.savefig(output_file, dpi=300)
plt.close()

print("\nPerformance comparison saved:")
print(output_file)


# ---------------------------------
# Plot 2: False Positive and
# False Negative Rates
# ---------------------------------

error_metrics = ["fpr", "fnr"]

error_summary = (
    df.groupby("method")[error_metrics]
    .mean()
)

fig, ax = plt.subplots(figsize=(9, 6))

x = np.arange(len(error_metrics))
width = 0.25

for i, method in enumerate(methods):

    values = [
        error_summary.loc[method, metric]
        for metric in error_metrics
    ]

    ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=method,
    )

ax.set_xlabel("Error Metrics")
ax.set_ylabel("Rate")
ax.set_title("False Positive and False Negative Rates")

ax.set_xticks(x)
ax.set_xticklabels(["FPR", "FNR"])

ax.set_ylim(0, 1.15)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_file = PLOTS_PATH / "test_error_rates.png"

plt.savefig(output_file, dpi=300)
plt.close()

print("\nError rates chart saved:")
print(output_file)


print("\nAll test plots generated successfully.")


# ---------------------------------
# Plot 3: Confusion Matrices
# Aggregated across all seeds
# ---------------------------------

methods = ["Random", "Fixed-priority", "DQN"]

for method in methods:

    method_data = df[df["method"] == method]

    tp = int(method_data["tp"].sum())
    tn = int(method_data["tn"].sum())
    fp = int(method_data["fp"].sum())
    fn = int(method_data["fn"].sum())

    # Rows: Actual class
    # Columns: Predicted class
    # Class 0 = Non-vulnerable
    # Class 1 = Vulnerable

    cm = np.array([
        [tn, fp],
        [fn, tp],
    ])

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm)

    ax.set_title(
        f"{method} - Confusion Matrix (5 Seeds)"
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_xticklabels([
        "Non-vulnerable",
        "Vulnerable"
    ])

    ax.set_yticks([0, 1])
    ax.set_yticklabels([
        "Non-vulnerable",
        "Vulnerable"
    ])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14,
            )

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    safe_name = method.lower().replace("-", "_")

    output_file = (
        PLOTS_PATH /
        f"confusion_matrix_{safe_name}.png"
    )

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"Confusion matrix saved: {output_file}")


print("\nAll confusion matrices generated successfully.")


# ---------------------------------
# Plot 4: DQN Performance by Severity
# ---------------------------------

case_file = RESULTS_PATH / "dqn_test_case_details.csv"

if not case_file.exists():
    raise FileNotFoundError(
        f"DQN case details not found: {case_file}"
    )

case_df = pd.read_csv(case_file)

# Correct predictions: TP and TN
case_df["correct"] = case_df["outcome"].isin(["TP", "TN"]).astype(int)

severity_summary = (
    case_df.groupby("severity")
    .agg(
        accuracy=("correct", "mean"),
        cases=("case_id", "count"),
    )
    .reindex(["Low", "Medium", "High", "Critical"])
    .dropna()
)

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    severity_summary.index,
    severity_summary["accuracy"],
)

ax.set_xlabel("Severity Level")
ax.set_ylabel("Accuracy")
ax.set_title("DQN Performance by Severity")
ax.set_ylim(0, 1.15)
ax.grid(axis="y", alpha=0.3)

for bar, count in zip(bars, severity_summary["cases"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.025,
        f"n={count}",
        ha="center",
    )

plt.tight_layout()

output_file = PLOTS_PATH / "dqn_performance_by_severity.png"
plt.savefig(output_file, dpi=300)
plt.close()

print("Severity chart saved:", output_file)


# ---------------------------------
# Plot 5: DQN Performance by Vulnerability Type
# ---------------------------------

type_summary = (
    case_df.groupby("vuln_type")
    .agg(
        accuracy=("correct", "mean"),
        cases=("case_id", "count"),
    )
    .sort_values("accuracy", ascending=True)
)

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    type_summary.index,
    type_summary["accuracy"],
)

ax.set_xlabel("Accuracy")
ax.set_ylabel("Vulnerability Type")
ax.set_title("DQN Performance by Vulnerability Type")
ax.set_xlim(0, 1.15)
ax.grid(axis="x", alpha=0.3)

for bar, count in zip(bars, type_summary["cases"]):
    ax.text(
        bar.get_width() + 0.025,
        bar.get_y() + bar.get_height() / 2,
        f"n={count}",
        va="center",
    )

plt.tight_layout()

output_file = PLOTS_PATH / "dqn_performance_by_vulnerability_type.png"
plt.savefig(output_file, dpi=300)
plt.close()

print("Vulnerability type chart saved:", output_file)
