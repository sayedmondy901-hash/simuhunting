# How the RL Agent Will Use This Dataset (design notes - environment not built yet)

## Roles of the files
* **`agent_view.csv`** is the only thing the agent can observe (through the environment).
* **`ground_truth.csv`** is loaded by the environment only, to compute rewards and metrics. It is never exposed in observations, `info` dicts shown to the agent, logs the agent reads, or metadata displayed during training.
* **`split`**: train on the 80 `train` cases; evaluate on the 20 `validation` cases the agent never trained on. This tests that the agent learned patterns (type, CVSS, attack vector, privileges...) instead of memorising CVE ids.

## Episode idea (MDP)
1. `reset()` draws a case from the chosen split.
2. **State** = numeric vector built from the case: one-hot `vuln_type`, `cvss_score/10`, attack vector, complexity, privileges, user interaction, C/I/A impact, reference count/types, plus `discovery_status` and steps used. (`case_id`, `vuln_id` and the CVE year are excluded.)
3. **Actions** (example set): inspect more evidence, request severity check, mark `vulnerable`, mark `non_vulnerable`, skip/deprioritise.
4. **Reward** comes from `ground_truth.csv`: + for the correct final decision, - for a wrong one, small negative per extra step (encourages deciding with few steps). False negatives on `vulnerable` cases can be penalised harder than false positives.
5. `discovery_status` moves `undiscovered -> discovered -> confirmed/dismissed` as the agent acts.

## Ready-made state vector
`mining/features.csv` already contains a numeric state vector per case (24 recommended features, all in [0, 1]); load it with `load_dataset.load_xy()`. `mining/mining_report.md` lists the baselines to beat (CVSS rule 66%, random forest 64-67%) and the shortcuts to avoid.

## Evaluation
Accuracy, precision, recall, F1 on the validation split; average steps per decision; per-category performance (10 categories) to see which vulnerability classes are hard.

## Rules to keep the experiment honest
* Never put `ground_truth` / `label_basis` in observations or in the per-step metadata display.
* Do not use `vuln_id`, `case_id` or CVE year as features.
* Re-run `python3 validate_dataset.py data` after any change to the CSVs.
* Report results over several random seeds (the dataset is small).
