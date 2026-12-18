import sys
import importlib.util
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE1_PATH = PROJECT_ROOT / "intelligent_hunting_1,2" / "phase1"

print("Phase 1 path:", PHASE1_PATH)
print("Path exists:", PHASE1_PATH.exists())
print("Dataset loader exists:", (PHASE1_PATH / "load_dataset.py").exists())

sys.path.insert(0, str(PHASE1_PATH))

spec = importlib.util.spec_from_file_location(
    "load_dataset",
    PHASE1_PATH / "load_dataset.py"
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

load_xy = module.load_xy

data = load_xy("default")

splits = {
    "Train": "train",
    "Validation": "val",
    "Test": "test",
}

print("DATASET CHECK")
print("-" * 40)

for name, tag in splits.items():
    X = data[f"X_{tag}"]
    y = data[f"y_{tag}"]
    ids = data[f"case_ids_{tag}"]

    print(f"\n{name}:")
    print("Cases:", len(ids))
    print("Features shape:", X.shape)
    print("Vulnerable:", int((y == 1).sum()))
    print("Non-vulnerable:", int((y == 0).sum()))

train_ids = set(data["case_ids_train"])
val_ids = set(data["case_ids_val"])
test_ids = set(data["case_ids_test"])

print("\n" + "-" * 40)
print("OVERLAP CHECK")
print("Train / Validation:", len(train_ids & val_ids))
print("Train / Test:", len(train_ids & test_ids))
print("Validation / Test:", len(val_ids & test_ids))

print("\nDuplicate Test IDs:", len(data["case_ids_test"]) - len(test_ids))
print("\nTest data check completed.")
