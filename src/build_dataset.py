#!/usr/bin/env python3
"""
Phase 1 - build the vulnerability dataset from REAL public CVE data.

Sources (all public, read-only, offline afterwards):
  * CISA KEV catalog (mirror: github.com/cisagov/kev-data)  -> positives
  * CVE Program records (github.com/CVEProject/cvelistV5)   -> description, CWE, CVSS, refs
  * CISA-ADP SSVC "Exploitation" field inside CVE records    -> used to pick safe negatives

No real system is scanned. Only published advisory metadata is downloaded.

Usage:  python3 -I build_dataset.py <kev.json> <cache_dir> <out_dir>
"""
import csv, json, os, random, re, ssl, sys, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

SEED = 42
YEARS = [2022, 2023, 2024, 2025]   # CVE years allowed for both classes (prevents year leakage)
PLACEHOLDERS = {"n/a", "na", "unknown", "none", "null", "tbd", ""}
# Non-KEV CVEs whose record has no product name; value taken from the CVE description text.
COMPONENT_OVERRIDES = {"CVE-2024-27497": "Linksys E2000"}
# Only 4 SSRF entries exist in KEV for this year window, so one slot moves to Authentication (large pool).
TARGET = {"SSRF": 4, "Authentication Weakness": 6}   # every other category: PER_CLASS_PER_CAT
PER_CLASS_PER_CAT = 5            # 10 categories x 5 x 2 classes = 100 rows
RAW = "https://raw.githubusercontent.com/CVEProject/cvelistV5/main/cves/{year}/{grp}xxx/{cve}.json"
CA = "/root/.ccr/ca-bundle.crt"

# CWE -> category (first matching CWE of a CVE decides its category)
CATEGORY_CWES = {
    "SQL Injection":              ["CWE-89"],
    "Cross-Site Scripting":       ["CWE-79"],
    "Path Traversal":             ["CWE-22"],
    "Access Control / IDOR":      ["CWE-639", "CWE-284", "CWE-863", "CWE-862"],
    "Authentication Weakness":    ["CWE-287", "CWE-306", "CWE-288", "CWE-798", "CWE-521"],
    "Command Injection":          ["CWE-78", "CWE-77"],
    "Code Injection":             ["CWE-94"],
    "Insecure Deserialization":   ["CWE-502"],
    "SSRF":                       ["CWE-918"],
    "Unrestricted File Upload":   ["CWE-434"],
}
CWE_TO_CAT = {cwe: cat for cat, l in CATEGORY_CWES.items() for cwe in l}

CTX = ssl.create_default_context(cafile=CA) if os.path.exists(CA) else ssl.create_default_context()


def cve_url(cve):
    _, year, num = cve.split("-")
    return RAW.format(year=year, grp=int(num) // 1000, cve=cve)


def fetch_record(cve, cache_dir):
    path = os.path.join(cache_dir, cve + ".json")
    if os.path.exists(path):
        try:
            return json.load(open(path)) or None
        except Exception:
            pass
    try:
        with urllib.request.urlopen(cve_url(cve), timeout=25, context=CTX) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            json.dump(None, open(path, "w"))
        return None
    except Exception:
        return None
    json.dump(data, open(path, "w"))
    return data


def parse_record(rec):
    """Return a flat dict of the fields we need, or None if unusable."""
    if not rec or rec.get("cveMetadata", {}).get("state") != "PUBLISHED":
        return None
    cna = rec["containers"]["cna"]
    adps = rec["containers"].get("adp", [])
    desc = next((d["value"] for d in cna.get("descriptions", []) if d.get("lang", "").startswith("en")), None)
    if not desc:
        return None
    # CWE
    cwes = []
    for pt in cna.get("problemTypes", []):
        for d in pt.get("descriptions", []):
            if d.get("cweId"):
                cwes.append(d["cweId"])
    for a in adps:
        for pt in a.get("problemTypes", []):
            for d in pt.get("descriptions", []):
                if d.get("cweId"):
                    cwes.append(d["cweId"])
    # CVSS v3.x (CNA first, then ADP)
    cvss, ssvc = None, None
    for src in [cna] + adps:
        for m in src.get("metrics", []):
            for k in ("cvssV3_1", "cvssV3_0"):
                if k in m and cvss is None and "baseScore" in m[k]:
                    cvss = m[k]
            if m.get("other", {}).get("type") == "ssvc" and ssvc is None:
                for o in m["other"]["content"].get("options", []):
                    if "Exploitation" in o:
                        ssvc = o["Exploitation"].lower()
    if cvss is None:
        return None
    cvss = fill_from_vector(cvss)
    # affected component
    aff = cna.get("affected", [{}])[0]
    vendor, product = aff.get("vendor", ""), aff.get("product", "")
    comp = f"{vendor} {product}".strip() if vendor and product and vendor.lower() != "n/a" else (product or vendor)
    refs = cna.get("references", [])
    tags = sorted({t for r in refs for t in r.get("tags", [])})
    return dict(
        description=re.sub(r"\s+", " ", desc).strip(), cwes=cwes, cvss=cvss, ssvc=ssvc,
        component=comp or "unknown", ref_count=len(refs), ref_tags=tags,
        date_published=rec["cveMetadata"].get("datePublished", "")[:10],
    )


_VEC = {
    "AV": ("attackVector", {"N": "NETWORK", "A": "ADJACENT_NETWORK", "L": "LOCAL", "P": "PHYSICAL"}),
    "AC": ("attackComplexity", {"L": "LOW", "H": "HIGH"}),
    "PR": ("privilegesRequired", {"N": "NONE", "L": "LOW", "H": "HIGH"}),
    "UI": ("userInteraction", {"N": "NONE", "R": "REQUIRED"}),
    "C": ("confidentialityImpact", {"N": "NONE", "L": "LOW", "H": "HIGH"}),
    "I": ("integrityImpact", {"N": "NONE", "L": "LOW", "H": "HIGH"}),
    "A": ("availabilityImpact", {"N": "NONE", "L": "LOW", "H": "HIGH"}),
}


def fill_from_vector(c):
    """Some records only carry vectorString; derive the missing detailed fields from it."""
    c = dict(c)
    for part in c.get("vectorString", "").split("/")[1:]:
        key, _, val = part.partition(":")
        if key in _VEC and _VEC[key][0] not in c:
            c[_VEC[key][0]] = _VEC[key][1].get(val, "UNKNOWN")
    return c


def severity(score):
    if score == 0: return "None"
    if score < 4.0: return "Low"
    if score < 7.0: return "Medium"
    if score < 9.0: return "High"
    return "Critical"


AV = {"NETWORK": "network", "ADJACENT_NETWORK": "adjacent network", "LOCAL": "local", "PHYSICAL": "physical"}


def build_evidence(p, cwe):
    """Neutral technical evidence. Deliberately excludes KEV membership / ransomware flags (label leakage)."""
    c = p["cvss"]
    parts = [
        f"Weakness {cwe}",
        f"attack vector: {AV.get(c.get('attackVector',''), 'unknown')}",
        f"complexity: {c.get('attackComplexity','?').lower()}",
        f"privileges required: {c.get('privilegesRequired','?').lower()}",
        f"user interaction: {c.get('userInteraction','?').lower()}",
        f"impact C/I/A: {c.get('confidentialityImpact','?')[:1]}/{c.get('integrityImpact','?')[:1]}/{c.get('availabilityImpact','?')[:1]}",
        f"{p['ref_count']} public references",
    ]
    interesting = [t for t in p["ref_tags"] if t in ("patch", "vendor-advisory", "exploit", "third-party-advisory")]
    if interesting:
        parts.append("reference types: " + ", ".join(interesting))
    return "; ".join(parts)


def category_of(cwes):
    for cwe in cwes:
        if cwe in CWE_TO_CAT:
            return CWE_TO_CAT[cwe], cwe
    return None, None


def make_row(cve, p, cat, cwe, label, basis):
    return dict(
        vuln_id=cve, vuln_type=cat, description=p["description"][:400],
        severity=severity(p["cvss"]["baseScore"]), cvss_score=float(p["cvss"]["baseScore"]),
        affected_component=p["component"][:120], evidence=build_evidence(p, cwe),
        ground_truth=label, discovery_status="undiscovered", label_basis=basis,
    )


def main(kev_path, cache_dir, out_dir):
    os.makedirs(cache_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
    rnd = random.Random(SEED)
    kev = json.load(open(kev_path))["vulnerabilities"]
    kev_ids = {v["cveID"] for v in kev}

    # ---------- positives (KEV) ----------
    by_cat = {c: [] for c in CATEGORY_CWES}
    for v in kev:
        cat, cwe = category_of(v.get("cwes", []))
        # same year window for BOTH classes, otherwise CVE age would leak the label
        if cat and int(v["cveID"].split("-")[1]) in YEARS:
            by_cat[cat].append((v["cveID"], cwe))
    pos_rows = []
    for cat, lst in by_cat.items():
        rnd.shuffle(lst)
        chosen, vendors = [], set()
        target = TARGET.get(cat, PER_CLASS_PER_CAT)
        batch = lst[:60]
        with ThreadPoolExecutor(16) as ex:
            recs = list(ex.map(lambda x: fetch_record(x[0], cache_dir), batch))
        for (cve, cwe), rec in zip(batch, recs):
            p = parse_record(rec)
            if not p: continue
            vend = p["component"].split()[0].lower() if p["component"] else ""
            if vend in vendors and len(chosen) < target - 1 and len(batch) > 25:
                continue                                  # prefer vendor diversity
            vendors.add(vend)
            chosen.append(make_row(cve, p, cat, cwe, "vulnerable", "listed in CISA KEV (exploited in the wild)"))
            if len(chosen) == target: break
        print(f"[pos] {cat}: {len(chosen)}/{target}  (KEV pool: {len(lst)})")
        pos_rows += chosen

    # ---------- negatives (real CVEs not in KEV, same categories) ----------
    quota = {c: [] for c in CATEGORY_CWES}
    tried = set()
    for rnd_i in range(30):
        if all(len(v) >= PER_CLASS_PER_CAT * 3 for v in quota.values()): break
        cands = []
        while len(cands) < 300:
            year = rnd.choice(YEARS)
            cve = f"CVE-{year}-{rnd.randint(1000, 40000):04d}"
            if cve in kev_ids or cve in tried: continue
            tried.add(cve); cands.append(cve)
        with ThreadPoolExecutor(16) as ex:
            recs = list(ex.map(lambda c: fetch_record(c, cache_dir), cands))
        for cve, rec in zip(cands, recs):
            p = parse_record(rec)
            if not p: continue
            cat, cwe = category_of(p["cwes"])
            if not cat or len(quota[cat]) >= PER_CLASS_PER_CAT * 3: continue
            if p["ssvc"] in ("active", "poc"): continue   # skip anything CISA flags as exploited / PoC
            basis = ("not in CISA KEV; CISA SSVC exploitation = none" if p["ssvc"] == "none"
                     else "not in CISA KEV; no CISA SSVC exploitation signal")
            quota[cat].append(make_row(cve, p, cat, cwe, "non_vulnerable", basis))
        print(f"[neg] round {rnd_i+1}: " + ", ".join(f"{k[:8]}={len(v)}" for k, v in quota.items()))
    neg_rows = []
    year_of = lambda r: int(r["vuln_id"].split("-")[1])
    for cat, lst in quota.items():
        # match each category's negatives to its positives' CVE years (closest year first),
        # so that the year cannot be used as a shortcut to guess the label
        lst.sort(key=lambda r: (not r["label_basis"].endswith("= none"), rnd.random()))
        pool, chosen = list(lst), []
        for py in sorted(year_of(r) for r in pos_rows if r["vuln_type"] == cat):
            if not pool: break
            best = min(pool, key=lambda r: (abs(year_of(r) - py), not r["label_basis"].endswith("= none")))
            pool.remove(best); chosen.append(best)
        neg_rows += chosen
        print(f"[neg] {cat}: {len(chosen)}/{TARGET.get(cat, PER_CLASS_PER_CAT)}")
    from collections import Counter
    print("[years] pos:", dict(sorted(Counter(year_of(r) for r in pos_rows).items())))
    print("[years] neg:", dict(sorted(Counter(year_of(r) for r in neg_rows).items())))

    rows = pos_rows + neg_rows

    # Placeholder components ("n/a") would leak the label: 9 of 10 such rows were KEV positives.
    # Positives -> vendor/product from the KEV entry itself; negatives -> documented manual override.
    kev_by_id = {v["cveID"]: v for v in kev}
    for r in rows:
        if r["affected_component"].strip().lower() in PLACEHOLDERS:
            if r["vuln_id"] in kev_by_id:
                k = kev_by_id[r["vuln_id"]]
                r["affected_component"] = f"{k['vendorProject']} {k['product']}".strip()[:120]
            elif r["vuln_id"] in COMPONENT_OVERRIDES:
                r["affected_component"] = COMPONENT_OVERRIDES[r["vuln_id"]]
            else:
                raise SystemExit(f"{r['vuln_id']}: placeholder component and no override - add one")
    rnd.shuffle(rows)

    # stratified 80/20 split (train / validation) per label x category
    groups = {}
    for r in rows: groups.setdefault((r["vuln_type"], r["ground_truth"]), []).append(r)
    for g in groups.values():
        for i, r in enumerate(g):
            r["split"] = "validation" if i == len(g) - 1 else "train"   # ~1 of 5 -> 20%
    rnd.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["case_id"] = f"CASE-{i:03d}"

    full_cols = ["case_id", "vuln_id", "vuln_type", "description", "severity", "cvss_score",
                 "affected_component", "evidence", "ground_truth", "discovery_status", "label_basis", "split"]
    agent_cols = [c for c in full_cols if c not in ("ground_truth", "label_basis")]
    truth_cols = ["case_id", "vuln_id", "ground_truth", "label_basis"]

    def dump(name, cols):
        with open(os.path.join(out_dir, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    dump("vulnerabilities.csv", full_cols)
    dump("agent_view.csv", agent_cols)
    dump("ground_truth.csv", truth_cols)
    print(f"\nWrote {len(rows)} rows ({len(pos_rows)} vulnerable / {len(neg_rows)} non_vulnerable) to {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
