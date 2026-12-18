# Data Mining Report - Vulnerability Dataset (Phase 1b)

100 real CVE cases (50 exploited-in-the-wild per CISA KEV, 50 not-known-exploited), 10 vulnerability categories.
All numbers below come from `mining/results.json` (regenerate with `python3 -I mine_dataset.py .`).

## TL;DR

1. **The task is hard, and that is good for an RL benchmark.** Best honest baselines reach about **64-67%** accuracy (chance = 50%). A one-rule CVSS threshold already gets **66%**, so a useful agent must beat that.
2. **Real signal exists but is modest:** CVSS score, "no privileges required", and high confidentiality impact.
3. **Two shortcuts are present** and are documented so nobody mistakes them for learning: description boilerplate (WordPress plugin text) and the product name. Both are kept *out* of the default feature set.
4. **One data bug was found and fixed during mining:** 10 rows had `affected_component = n/a/unknown`, and 9 of them were positives. Fixed (see "Data quality").

## 1. What the data says

| Signal | vulnerable | non_vulnerable | Note |
|---|---|---|---|
| CVSS mean / median | 8.56 / 9.35 | 7.42 / 7.40 | Single-feature AUC 0.68 (p = 0.002) |
| No privileges required | 76% | 46% | Strongest technical difference (p = 0.008) |
| High confidentiality impact | mean 0.91 | mean 0.72 | AUC 0.63 (p = 0.003) |
| Network attack vector | 92% | 84% | Not significant |
| Low attack complexity | 96% | 88% | Not significant |
| User interaction required | 10% | 12% | No difference |
| Vendor-advisory reference | 28% | 16% | Not significant (p = 0.23) |
| Reference count (mean) | 2.0 | 2.1 | No difference |

Both classes contain Critical and Medium cases, so severity alone cannot solve it. See `figures/fig1_eda_overview.png`.

**Categories do not separate the classes.** Clustering on the structured features (k = 4) gives clusters that follow vulnerability type (XSS, file-upload/command injection, IDOR/SSRF, deserialization/code injection), and every cluster is 43-56% vulnerable. A readable decision tree (depth 3, fitted on all data, interpretation only) says: *Critical severity -> vulnerable* (except file upload), and lower-severity cases are mostly classified non_vulnerable.

## 2. Shortcuts found (important for the next phase)

| Shortcut | Evidence | Handling |
|---|---|---|
| `kw_wordpress_plugin` | Fires in **14 non_vulnerable, 0 vulnerable** cases. Plugin-advisory boilerplate ("...WordPress is vulnerable to...", "makes it possible for authenticated attackers...") only appears in negatives. | In the optional `text` group, not in the default set |
| `kw_na_through` | Fires in **7 non_vulnerable, 0 vulnerable** ("from n/a through x.y" is generator boilerplate) | Same |
| Product name | A model that sees only `affected_component` (char n-grams) reaches **71% CV** - the best baseline of all. KEV positives are enterprise/network products; negatives include many small CMS plugins. | Not used as a feature. If the environment shows it to the agent, report results with and without it |
| Description wording | Description-only TF-IDF reaches 60%; description keywords alone reach **68%**, higher than all structured features (64%) | Keep text group optional |

Ablation on the random forest (all 35 features, CV accuracy): without text 63.6%, without vector 66.0%, without refs 67.7%, without category 67.7%, without CVSS 67.8%, all features 66.8%. Removing the text group hurts most (to 63.6%), removing the vector group costs a little (66.0%), and removing any of the others changes nothing meaningful. A group whose removal hurts the most while also being the easiest to game is the sign that text carries the shortcut.

## 3. Baselines

Repeated stratified CV: 5 folds x 10 repeats on all 100 cases. Validation column: fit on the 80 `train` cases, test on the 20 `validation` cases.

| Model | CV accuracy | CV F1 | CV AUC | Validation acc (n = 20) |
|---|---|---|---|---|
| Majority class | 50.0% | 0.00 | 0.50 | 50% |
| **CVSS threshold (1 rule)** | **65.5% +- 9.8** | 0.61 | 0.66 | 70% |
| Logistic regression (24 structured) | 54.3% +- 10.1 | 0.55 | 0.50 | 80% |
| Random forest (24 structured) | 63.6% +- 8.8 | 0.62 | 0.65 | 70% |
| Random forest (all 35) | 66.8% +- 10.0 | 0.68 | 0.74 | 65% |
| TF-IDF description only | 60.1% +- 9.4 | 0.59 | 0.70 | 65% |
| TF-IDF product name only | **71.2% +- 9.7** | 0.69 | 0.78 | 70% |

**Read the validation column carefully:** with 20 cases one case is 5 points, so it swings a lot (logistic regression scores 54% in CV but 80% on this one split). Use the repeated-CV numbers, and report several seeds.

## 4. Data quality fix made during mining

The validator in v1 only checked for empty cells, so `affected_component = n/a` passed. Of the 10 affected rows, **9 were vulnerable** - "n/a" would have meant "vulnerable". The 9 KEV positives now take vendor/product from the KEV entry; the 1 negative (CVE-2024-27497) is set to `Linksys E2000` from its description. Only those 10 cells changed; case ids, labels, and the split are unchanged. `validate_dataset.py` now fails on placeholder text (`n/a`, `unknown`, `none`, `null`, `tbd`).

## 5. Recommendations for Phase 2 (environment)

* Use the **24-feature default** from `feature_schema.json` as the observation (all values already in [0, 1] -> `Box(0, 1, (24,))`).
* Targets to beat: **66%** (CVSS rule) and **64-67%** (random forest). An RL agent that cannot beat the one-rule baseline has not learned anything useful.
* Do not show `vuln_id`, `case_id` or `affected_component` as features. If metadata is displayed for readability, keep the label and `label_basis` out of it.
* Report mean and SD over several seeds; with 100 cases a single run is noise.
* Consider asymmetric rewards: missing an exploited vulnerability (false negative) costs more than a false alarm.

## 6. Files

| File | Purpose |
|---|---|
| `mining/features.csv` | 100 x 35 numeric features + `case_id`, `split` (no label) |
| `mining/labels.csv` | `case_id`, `split`, `y` (1 = vulnerable), `label` - environment only |
| `mining/feature_schema.json` | Feature names, groups, ranges, descriptions, recommended set |
| `mining/results.json` | Every statistic quoted here |
| `mining/figures/` | `fig1_eda_overview.png`, `fig2_baselines_signals.png` |
| `load_dataset.py` | `load_xy()`, `load_agent_view()`, `load_labels()` |
| `mine_dataset.py` | Reproduces everything (`python3 -I mine_dataset.py .`) |

Limitations: 100 cases; the label means "known exploited", not "has a flaw"; EPSS was unavailable so SSVC was used to pick negatives; hypothesis tests are exploratory (many features tested, no multiple-comparison correction).
