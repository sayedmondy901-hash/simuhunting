#!/usr/bin/env python3
"""
Validate the Phase 1 vulnerability dataset.

Checks
  1. Required columns exist in every file.
  2. No missing / empty values in required fields, and no placeholder text
     ("n/a", "unknown", ...) in affected_component / description / evidence.
  3. CVSS score is numeric and inside 0.0 - 10.0.
  4. No duplicate vuln_id / case_id.
  5. Severity matches the CVSS v3 band of the score.
  6. Categorical fields only use allowed values.
  7. Label hiding: agent_view.csv must NOT contain ground_truth / label_basis,
     and ground_truth.csv must cover exactly the same cases as agent_view.csv.
  8. Class balance + split sanity (warnings only).

Usage:  python3 validate_dataset.py [data_dir]        (default: ./data)
Exit code: 0 = valid, 1 = errors found.
"""
import csv, os, re, sys
from collections import Counter

REQUIRED_FULL = ["case_id", "vuln_id", "vuln_type", "description", "severity", "cvss_score",
                 "affected_component", "evidence", "ground_truth", "discovery_status", "split"]
REQUIRED_AGENT = [c for c in REQUIRED_FULL if c != "ground_truth"]
FORBIDDEN_IN_AGENT = {"ground_truth", "label_basis"}
ALLOWED = {
    "severity": {"None", "Low", "Medium", "High", "Critical"},
    "ground_truth": {"vulnerable", "non_vulnerable"},
    "discovery_status": {"undiscovered", "discovered", "confirmed", "dismissed"},
    "split": {"train", "validation"},
    "vuln_type": {"SQL Injection", "Cross-Site Scripting", "Path Traversal", "Access Control / IDOR",
                  "Authentication Weakness", "Command Injection", "Code Injection",
                  "Insecure Deserialization", "SSRF", "Unrestricted File Upload"},
}
PLACEHOLDERS = {"n/a", "na", "unknown", "none", "null", "tbd", "-"}
CVE_RE = re.compile(r"^CVE-\d{4}-\d{4,}$")


def severity_for(score):
    if score == 0: return "None"
    if score < 4.0: return "Low"
    if score < 7.0: return "Medium"
    if score < 9.0: return "High"
    return "Critical"


def load(path, errors):
    if not os.path.exists(path):
        errors.append(f"[file] missing file: {path}")
        return None, []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r), (r.fieldnames or [])


def main(data_dir):
    errors, warnings = [], []
    full, full_cols = load(os.path.join(data_dir, "vulnerabilities.csv"), errors)
    agent, agent_cols = load(os.path.join(data_dir, "agent_view.csv"), errors)
    truth, truth_cols = load(os.path.join(data_dir, "ground_truth.csv"), errors)

    if full is not None:
        # 1. columns
        for c in REQUIRED_FULL:
            if c not in full_cols: errors.append(f"[columns] vulnerabilities.csv missing column '{c}'")
        # 2-6. row checks
        seen_ids, seen_cases = {}, {}
        for i, row in enumerate(full, start=2):                       # line 1 = header
            where = f"line {i} ({row.get('vuln_id') or row.get('case_id') or '?'})"
            for c in REQUIRED_FULL:                                   # 2. missing values
                if c in row and (row[c] is None or str(row[c]).strip() == ""):
                    errors.append(f"[missing] {where}: empty '{c}'")
            for c in ("affected_component", "description", "evidence"):   # 2b. placeholder text = hidden missing value
                if (row.get(c) or "").strip().lower() in PLACEHOLDERS:
                    errors.append(f"[placeholder] {where}: '{c}' contains placeholder '{row[c]}'")
            vid, cid = (row.get("vuln_id") or "").strip(), (row.get("case_id") or "").strip()
            if vid and not CVE_RE.match(vid):
                errors.append(f"[format] {where}: vuln_id '{vid}' is not a valid CVE id")
            if vid in seen_ids: errors.append(f"[duplicate] {where}: vuln_id already used on line {seen_ids[vid]}")
            elif vid: seen_ids[vid] = i
            if cid in seen_cases: errors.append(f"[duplicate] {where}: case_id already used on line {seen_cases[cid]}")
            elif cid: seen_cases[cid] = i
            raw = (row.get("cvss_score") or "").strip()               # 3. CVSS
            score = None
            if raw:
                try:
                    score = float(raw)
                    if not 0.0 <= score <= 10.0: errors.append(f"[cvss] {where}: score {score} outside 0.0-10.0")
                except ValueError:
                    errors.append(f"[cvss] {where}: score '{raw}' is not a number")
            sev = (row.get("severity") or "").strip()                 # 5. severity vs score
            if score is not None and 0.0 <= score <= 10.0 and sev in ALLOWED["severity"]:
                if severity_for(score) != sev:
                    errors.append(f"[severity] {where}: '{sev}' does not match score {score} (expected {severity_for(score)})")
            for field, allowed in ALLOWED.items():                    # 6. allowed values
                v = (row.get(field) or "").strip()
                if v and v not in allowed: errors.append(f"[value] {where}: {field}='{v}' not in allowed set")
        # 8. sanity warnings
        gt = Counter(r.get("ground_truth") for r in full)
        if gt and min(gt.values()) < 0.3 * len(full): warnings.append(f"class imbalance: {dict(gt)}")
        sp = Counter(r.get("split") for r in full)
        if "validation" not in sp: warnings.append("no validation split present")
        if len(full) != 100: warnings.append(f"expected 100 rows, found {len(full)}")

    # 7. label hiding
    if agent is not None:
        leaked = FORBIDDEN_IN_AGENT & set(agent_cols)
        if leaked: errors.append(f"[leak] agent_view.csv exposes hidden columns: {sorted(leaked)}")
        for c in REQUIRED_AGENT:
            if c not in agent_cols: errors.append(f"[columns] agent_view.csv missing column '{c}'")
        ids = [r.get("vuln_id") for r in agent]
        if len(ids) != len(set(ids)): errors.append("[duplicate] agent_view.csv has duplicate vuln_id values")
    if agent is not None and truth is not None:
        a, t = {r["case_id"] for r in agent}, {r["case_id"] for r in truth}
        if a != t: errors.append(f"[mismatch] agent_view and ground_truth differ on {len(a ^ t)} case(s)")
        for r in truth:
            if r.get("ground_truth") not in ALLOWED["ground_truth"]:
                errors.append(f"[value] ground_truth.csv {r.get('case_id')}: bad label '{r.get('ground_truth')}'")
    if full is not None and truth is not None:
        fm = {r["case_id"]: r["ground_truth"] for r in full}
        diff = [r["case_id"] for r in truth if fm.get(r["case_id"]) != r["ground_truth"]]
        if diff: errors.append(f"[mismatch] ground_truth.csv disagrees with vulnerabilities.csv on {diff[:5]}")

    print(f"Checked: {data_dir}")
    if full is not None: print(f"Rows: {len(full)} | labels: {dict(Counter(r.get('ground_truth') for r in full))}")
    for w in warnings: print("WARN ", w)
    for e in errors: print("ERROR", e)
    print("RESULT:", "PASS - dataset is valid" if not errors else f"FAIL - {len(errors)} error(s)")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data"))
