
from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

AGENT_PATH = PROJECT_ROOT / "AI_AGENT"

PHASE1_PATH = (
    PROJECT_ROOT
    / "intelligent_hunting_1,2"
    / "phase1"
)

PHASE2_PATH = (
    PROJECT_ROOT
    / "intelligent_hunting_1,2"
    / "phase2_environment"
)

PHASE4_PATH = PROJECT_ROOT / "phase4_training"

PHASE5_PATH = PROJECT_ROOT / "phase5_testing"

# Trained model checkpoint
CHECKPOINT_PATH = (
    PHASE4_PATH
    / "phase4_training"
    / "results_run4"
    / "checkpoints"
    / "dqn_episode_400.pt"
)

# Evaluation settings
POOL_SIZE = 10
INSPECTION_BUDGET = 5

# Multiple random seeds
SEEDS = [42, 123, 2024, 2025, 2026]

# Output directories
RESULTS_PATH = PHASE5_PATH / "results"
PLOTS_PATH = PHASE5_PATH / "plots"
REPORTS_PATH = PHASE5_PATH / "reports"

# Create output directories if they do not exist
for directory in [RESULTS_PATH, PLOTS_PATH, REPORTS_PATH]:
    directory.mkdir(parents=True, exist_ok=True)
# Baseline settings
CVSS_THRESHOLD = 7.0