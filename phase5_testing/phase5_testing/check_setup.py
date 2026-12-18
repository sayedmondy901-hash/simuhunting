
from config.evaluation_config import (
    PROJECT_ROOT,
    AGENT_PATH,
    PHASE1_PATH,
    PHASE2_PATH,
    CHECKPOINT_PATH,
    PHASE5_PATH,
)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


paths = {
    "Project": PROJECT_ROOT,
    "AI Agent": AGENT_PATH,
    "Phase 1": PHASE1_PATH,
    "Phase 2": PHASE2_PATH,
    "Checkpoint": CHECKPOINT_PATH,
    "Phase 5": PHASE5_PATH,
}

for name, path in paths.items():
    print(f"{name}: {'OK' if path.exists() else 'MISSING'}")
    print(f"  {path}")
