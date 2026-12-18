
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "intelligent_hunting_1,2" / "phase1" / "data"
PLOTS_PATH = PROJECT_ROOT / "phase5_testing" / "plots"
RESULTS_PATH = PROJECT_ROOT / "phase5_testing" / "results"

PLOTS_PATH.mkdir(parents=True, exist_ok=True)
RESULTS_PATH.mkdir(parents=True, exist_ok=True)

# Load data
agent_view = pd.read_csv(DATA_PATH / "agent_view.csv")
ground_truth = pd.read_csv(DATA_PATH / "ground_truth.csv")

# Select the complete test split
test_df = agent_view[agent_view["split"] == "test"].copy()

# Join actual labels using case_id
test_df = test_df.merge(
    ground_truth[["case_id", "ground_truth"]],
    on="case_id",
    how="left",
    validate="one_to_one"
)

# Validate data
assert len(test_df) == 112, f"Expected 112 test cases, found {len(test_df)}"
assert test_df["ground_truth"].notna().all(), "Missing ground-truth labels"
assert test_df["case_id"].is_unique, "Duplicate test case IDs"

print("Full test analysis loaded successfully")
print("Number of test cases:", len(test_df))
print("\nGround truth distribution:")
print(test_df["ground_truth"].value_counts())

# ---------------------------------
# 1. Vulnerability Type Distribution
# ---------------------------------

type_table = pd.crosstab(
    test_df["vuln_type"],
    test_df["ground_truth"]
)

type_table = type_table.sort_values(
    by=list(type_table.columns),
    ascending=False
)

type_table.to_csv(
    RESULTS_PATH / "full_test_vulnerability_type_distribution.csv"
)

ax = type_table.plot(
    kind="barh",
    stacked=True,
    figsize=(11, 8)
)

ax.set_title("Vulnerability Type Distribution - Full Test Set")
ax.set_xlabel("Number of Cases")
ax.set_ylabel("Vulnerability Type")
ax.grid(axis="x", alpha=0.3)
ax.legend(title="Ground Truth")

plt.tight_layout()
plt.savefig(
    PLOTS_PATH / "full_test_vulnerability_type_distribution.png",
    dpi=300
)
plt.close()

print("Full test vulnerability type chart saved.")

# ---------------------------------
# 2. Severity Distribution
# ---------------------------------

severity_order = ["Low", "Medium", "High", "Critical"]

severity_table = pd.crosstab(
    test_df["severity"],
    test_df["ground_truth"]
).reindex(severity_order, fill_value=0)

severity_table.to_csv(
    RESULTS_PATH / "full_test_severity_distribution.csv"
)

ax = severity_table.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 6)
)

ax.set_title("Severity Distribution - Full Test Set")
ax.set_xlabel("Severity Level")
ax.set_ylabel("Number of Cases")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Ground Truth")

plt.tight_layout()
plt.savefig(
    PLOTS_PATH / "full_test_severity_distribution.png",
    dpi=300
)
plt.close()

print("Full test severity chart saved.")

print("\nFull test analysis completed successfully.")
