# Phase 2 — Intelligent Hunting Custom Gymnasium Environment

## Purpose and scope
This is an **offline, budgeted candidate-selection and triage simulator** built on Phase 1. In each episode the Agent receives a pool of 10 CVE cases and has a limited decision budget (default: 5). It selects which candidate to handle and predicts whether that CVE is listed in CISA KEV (`vulnerable`) or is not known as exploited under Phase 1's label definition (`non_vulnerable`), or defers it.

**Important label semantics:** `vulnerable` means listed in CISA KEV (known exploited in the wild); `non_vulnerable` means not listed under Phase 1's KEV/SSVC-derived labeling rule. It does NOT mean that the latter CVE is harmless or that no vulnerability exists. This environment does not discover new flaws, scan systems, exploit anything, or contact external services.

## Phase 1 inputs
The environment reuses Phase 1's `load_dataset.py` and `load_xy("default")`, which returns the 24 `recommended_default` numeric features and the established 80/20 train/validation split. It does not independently preprocess the dataset. Labels are loaded by the Phase 1 loader and retained privately inside the environment for reward calculation only.

Expected layout:

```text
project/
├── phase1/
│   ├── load_dataset.py
│   └── mining/
│       ├── features.csv
│       ├── labels.csv
│       └── feature_schema.json
└── phase2_environment/
    ├── cyber_env.py
    ├── requirements.txt
    └── tests/test_environment.py
```

## Install and run

```bash
python -m pip install -r requirements.txt
python cyber_env.py --phase1-dir ../phase1 --split train --seed 7
```

The demo uses random actions only as a smoke test; it is not PPO training.

## Observation space
A flat `float32` vector of length **252**:
- 10 candidate slots × 24 Phase 1 recommended features = 240 values;
- 10 active/pending flags;
- remaining decision-budget fraction;
- used decision-budget fraction.

All values are in `[0, 1]`. CVE IDs, case IDs, CVE year, labels, and label provenance are excluded. Candidate slots are randomly sampled from the selected split at reset.

## Action space
`spaces.Discrete(31)` for the default pool size of 10:
- `slot * 3 + 0`: predict candidate is KEV-listed / known exploited;
- `slot * 3 + 1`: predict candidate is not KEV-listed / not known exploited;
- `slot * 3 + 2`: defer candidate;
- `30`: end the episode early.

The selected slot is therefore part of the action. Each candidate can be handled once. A repeated action against an already handled candidate receives a penalty and consumes a step; it does not reveal labels.

### Evidence request limitation
Phase 1 supplies a static feature vector and evidence summary, not staged evidence that can be revealed incrementally. Therefore this Phase 2 implementation does **not** pretend to provide new evidence on request. If the team later creates a documented synthetic evidence-stage dataset, a genuine evidence-request action can be added in a backward-compatible design revision.

## Reward design
Default configurable rewards:
- correct KEV-positive classification: `+3.0`;
- correct not-KEV classification: `+1.0`;
- false positive: `-2.0`;
- false negative: `-4.0`;
- defer: `-0.15`;
- each handled decision: `-0.05` cost;
- repeated handled candidate: `-0.5`;
- early termination: modest penalty for remaining positive cases.

These are initial experimental values, not scientifically optimized constants. Tune them only on training data and report sensitivity. Ground-truth comparisons occur internally and are never returned in observations or per-step `info`.

## Episode lifecycle
`reset()` samples a candidate pool without replacement from the requested split. `step()` handles one candidate decision, updates budget and history, and returns the Gymnasium five-tuple. An episode terminates when the budget is exhausted, all candidates are handled, or the Agent selects the end action. The environment does not currently use time-limit truncation (`truncated=False`).

## Train/validation discipline
- Use `split="train"` for Agent training.
- Use `split="validation"` only for held-out evaluation.
- Do not tune rewards or hyperparameters on validation results.
- Report several seeds and compare against random selection and fixed CVSS-priority baselines.
- Since the dataset is small and labels are derived from public status, PPO may not outperform simpler supervised or ranking methods. Treat that as a valid experimental result.

## Tests and checker
From `phase2_environment/`:

```bash
pytest -q
python - <<'PY'
from gymnasium.utils.env_checker import check_env
from cyber_env import CyberVulnerabilityEnv

env = CyberVulnerabilityEnv(phase1_dir="../phase1", split="train", seed=7)
check_env(env, skip_render_check=True)
print("Gymnasium environment checks passed")
PY
```

## API summary
- `CyberVulnerabilityEnv(phase1_dir, split, pool_size=10, inspection_budget=5)`
- `reset(seed=...) -> (observation, info)`
- `step(action) -> (observation, reward, terminated, truncated, info)`
- `render()` provides a text-only simulator view without labels.
- `get_episode_summary()` is an evaluation-side aggregate helper. Do not expose it to the training policy or use it as an observation.

## Verification
Verified with gymnasium 1.4.0, numpy 2.5.4, pandas 3.0.6, pytest 9.2.0 (Python 3.12):
- `pytest tests/` -> 7 passed (includes `gymnasium.utils.env_checker.check_env`)
- 200 random-policy episodes on both `train` and `validation` splits ran without errors.
See `TEST_RESULTS.txt`.

## Known limitation
Phase 1 provides no staged evidence, so there is no "Request More Evidence" action.
The agent sees fixed features and can only classify, defer, or end the episode.
