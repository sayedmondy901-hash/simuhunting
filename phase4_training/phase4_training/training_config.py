from pathlib import Path

# تحديد جذر المشروع (C:\simuhunting) تلقائياً
_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = next(p for p in _HERE.parents if (p / "AI_AGENT").exists())

AGENT_PATH = PROJECT_ROOT / "AI_AGENT"
PHASE2_PATH = PROJECT_ROOT / "intelligent_hunting_1,2" / "phase2_environment"
PHASE1_PATH = PROJECT_ROOT / "intelligent_hunting_1,2" / "phase1"

# Results paths
RESULTS_PATH = _HERE / "results_run4"
CHECKPOINTS_PATH = RESULTS_PATH / "checkpoints"

# Training settings
SEED = 42
NUM_EPISODES = 2000
POOL_SIZE = 10
INSPECTION_BUDGET = 5

# Double DQN settings
LEARNING_RATE = 5e-4
GAMMA = 0.2
BATCH_SIZE = 64
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.998
TARGET_UPDATE_FREQ = 20

# Save settings
SAVE_EVERY = 100

# Balanced rewards (عشان يتعلم يفرق بجد بين الثغرة ومش الثغرة)
FALSE_POSITIVE_PENALTY = -2.5
FALSE_NEGATIVE_PENALTY = -3.0
TRUE_POSITIVE_REWARD = 2.5
TRUE_NEGATIVE_REWARD = 2.5
DEFER_PENALTY = -0.15
DECISION_COST = -0.05