# Data Dictionary - Phase 1 Vulnerability Dataset

Offline dataset for the RL Vulnerability Hunting Agent. **100 real, public CVE records** (no synthetic rows, no scanning of any live system).

## Files

| File | Who may read it | Content |
|---|---|---|
| `data/agent_view.csv` | Agent + environment | 100 cases, **no labels** |
| `data/ground_truth.csv` | **Environment only** (reward computation) | `case_id`, `vuln_id`, `ground_truth`, `label_basis` |
| `data/vulnerabilities.csv` | Humans / validation / analysis | everything in one table |
| `validate_dataset.py` | - | validation script |
| `build_dataset.py` | - | reproducible builder (seed = 42) |

## Columns

| Column | Type | In agent_view | Description |
|---|---|:-:|---|
| `case_id` | string `CASE-001..100` | yes | Internal unique row id. Do **not** feed to the model as a feature. |
| `vuln_id` | string `CVE-YYYY-NNNN+` | yes | Public CVE id. Unique. For display/logging only - not a feature (year-correlated). |
| `vuln_type` | enum (10) | yes | Vulnerability class, derived from the CWE (see mapping below). |
| `description` | text (<=400 chars) | yes | Official CVE description. |
| `severity` | enum `None/Low/Medium/High/Critical` | yes | CVSS v3 band of `cvss_score` (0 = None, 0.1-3.9 Low, 4-6.9 Medium, 7-8.9 High, 9-10 Critical). |
| `cvss_score` | float 0.0-10.0 | yes | CVSS v3.x base score from the CVE record. |
| `affected_component` | string | yes | Vendor + product from the CVE record. |
| `evidence` | text | yes | Neutral technical indicators: CWE id, attack vector, complexity, privileges, user interaction, C/I/A impact, number and type of public references. **Deliberately excludes** KEV membership and ransomware flags. |
| `discovery_status` | enum | yes | Runtime state, starts as `undiscovered`; the environment will update it (`discovered`, `confirmed`, `dismissed`). |
| `split` | enum `train/validation` | yes | Stratified 80/20 split (per category x label). |
| `ground_truth` | enum `vulnerable/non_vulnerable` | **NO** | Hidden label. |
| `label_basis` | text | **NO** | Why the label was assigned (provenance). |

## Label meaning (important)

* **`vulnerable`** = the CVE is listed in the **CISA Known Exploited Vulnerabilities (KEV)** catalog -> exploited in the wild.
* **`non_vulnerable`** = a real CVE of the same category that is **not in KEV** and that CISA's SSVC data marks `Exploitation: none` (49 of 50; 1 has no SSVC entry). It is a real weakness on paper but there is no evidence of exploitation, so the agent should learn to *deprioritise* it.

So the label is **"actively exploitable / worth hunting"** vs **"not known to be exploited"**, not "has a CVE" vs "no flaw". This is the Option A definition agreed with the team.

## Categories and CWE mapping

| `vuln_type` | CWEs | Cases (vuln + non-vuln) |
|---|---|:-:|
| SQL Injection | CWE-89 | 5 + 5 |
| Cross-Site Scripting | CWE-79 | 5 + 5 |
| Path Traversal | CWE-22 | 5 + 5 |
| Access Control / IDOR | CWE-639, 284, 863, 862 | 5 + 5 |
| Authentication Weakness | CWE-287, 306, 288, 798, 521 | 6 + 6 |
| Command Injection | CWE-78, 77 | 5 + 5 |
| Code Injection | CWE-94 | 5 + 5 |
| Insecure Deserialization | CWE-502 | 5 + 5 |
| SSRF | CWE-918 | 4 + 4 |
| Unrestricted File Upload | CWE-434 | 5 + 5 |

SSRF has 4 and Authentication 6 because KEV contains only 4 SSRF entries in the chosen year window.

## Sources

* CISA KEV catalog, mirror `github.com/cisagov/kev-data` (catalog version 2026.12.04, CC0).
* CVE Program records, `github.com/CVEProject/cvelistV5` (description, CWE, CVSS, references, CISA-ADP SSVC).

## Anti-leakage measures

* Same CVE-year window (2022-2025) and matched year distribution for both classes (pos 6/9/21/14 vs neg 5/10/21/14 for 2022/23/24/25).
* `evidence` contains no KEV / ransomware / SSVC information.
* `ground_truth` and `label_basis` live in a separate file.
* CVSS ranges overlap heavily (mean 8.6 for vulnerable vs 7.4 for non_vulnerable; both classes contain Critical and Medium cases), so a simple score threshold is a weak but not a perfect baseline - worth reporting as a baseline for the agent to beat.

## Change log

* **v1.1** - `affected_component` placeholders fixed. 10 rows had `n/a`/`unknown` (9 of them vulnerable, a label shortcut). KEV positives now use the KEV vendor/product; CVE-2024-27497 is set to `Linksys E2000` from its description. No other cell, id, label or split changed. The validator now rejects placeholder text.
* **v1.0** - first release.

## Mined features

`mining/features.csv` (35 numeric features in [0, 1]), `mining/labels.csv` and `mining/feature_schema.json` are derived from this dataset; see `mining/mining_report.md` for findings and `load_dataset.py` to load them.

## Known limitations

* 100 rows is small: use the validation split for model selection and report variance over several seeds.
* EPSS could not be used (blocked in the build environment); SSVC replaces it for choosing negatives.
* `description` wording can still carry weak hints (vendor style). Treat results as a prototype benchmark.
* KEV (positives) skews to enterprise/network products; negatives include more small-vendor CMS/plugin CVEs. Product type is therefore a mild shortcut worth monitoring.
* The original brief said "synthetic only"; real public advisory data is used instead (no exploit code, no live interaction).
