#!/usr/bin/env python3
import csv, json, os, random, re, ssl, sys, urllib.request, urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

SEED = 42
YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
PLACEHOLDERS = {"n/a", "na", "unknown", "none", "null", "tbd", ""}
COMPONENT_OVERRIDES = {"CVE-2024-27497": "Linksys E2000"}

# رفع العدد لـ 50 لكل نوع (يطلع لحد 1000 ثغرة متوازنة حسب المتاح في KEV)
TARGET = {}
PER_CLASS_PER_CAT = 50

KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
RAW = "https://raw.githubusercontent.com/CVEProject/cvelistV5/main/cves/{year}/{grp}xxx/{cve}.json"
CA = "/root/.ccr/ca-bundle.crt"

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
            return json.load(open(path, encoding="utf-8")) or None
        except Exception:
            pass
    try:
        with urllib.request.urlopen(cve_url(cve), timeout=20, context=CTX) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            json.dump(None, open(path, "w", encoding="utf-8"))
        return None
    except Exception:
        return None
    json.dump(data, open(path, "w", encoding="utf-8"))
    return data


def parse_record(rec):
    if not rec or rec.get("cveMetadata", {}).get("state") != "PUBLISHED":
        return None
    cna = rec["containers"]["cna"]
    adps = rec["containers"].get("adp", [])
    desc = next((d["value"] for d in cna.get("descriptions", []) if d.get("lang", "").startswith("en")), None)
    if not desc:
        return None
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


def ensure_kev(kev_path):
    if not os.path.exists(kev_path):
        print(f"Downloading CISA KEV catalog to {kev_path} ...")
        with urllib.request.urlopen(KEV_URL, timeout=30, context=CTX) as r:
            data = r.read()
        with open(kev_path, "wb") as f:
            f.write(data)


def main(kev_path="kev.json", cache_dir="cve_cache", out_dir="data"):
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    ensure_kev(kev_path)

    rnd = random.Random(SEED)
    kev = json.load(open(kev_path, encoding="utf-8"))["vulnerabilities"]
    kev_ids = {v["cveID"] for v in kev}

    # ---------- 1. Positives (KEV) ----------
    by_cat = {c: [] for c in CATEGORY_CWES}
    for v in kev:
        cat, cwe = category_of(v.get("cwes", []))
        if cat and int(v["cveID"].split("-")[1]) in YEARS:
            by_cat[cat].append((v["cveID"], cwe))

    pos_rows = []
    pos_counts = {}
    for cat, lst in by_cat.items():
        rnd.shuffle(lst)
        chosen = []
        target = TARGET.get(cat, PER_CLASS_PER_CAT)
        batch = lst[: max(target * 2, 120)]
        with ThreadPoolExecutor(24) as ex:
            recs = list(ex.map(lambda x: fetch_record(x[0], cache_dir), batch))
        for (cve, cwe), rec in zip(batch, recs):
            p = parse_record(rec)
            if not p:
                continue
            chosen.append(make_row(cve, p, cat, cwe, "vulnerable", "listed in CISA KEV (exploited in the wild)"))
            if len(chosen) == target:
                break
        pos_counts[cat] = len(chosen)
        print(f"[pos] {cat}: {len(chosen)}/{target}  (KEV pool: {len(lst)})")
        pos_rows += chosen

    # ---------- 2. Negatives (Real CVEs not in KEV) ----------
    quota = {c: [] for c in CATEGORY_CWES}
    tried = set()
    for rnd_i in range(120):
        if all(len(quota[c]) >= pos_counts[c] * 2 for c in CATEGORY_CWES):
            break
        cands = []
        while len(cands) < 400:
            year = rnd.choice(YEARS)
            cve = f"CVE-{year}-{rnd.randint(1000, 45000):04d}"
            if cve in kev_ids or cve in tried:
                continue
            tried.add(cve)
            cands.append(cve)
        with ThreadPoolExecutor(24) as ex:
            recs = list(ex.map(lambda c: fetch_record(c, cache_dir), cands))
        for cve, rec in zip(cands, recs):
            p = parse_record(rec)
            if not p or p["component"].strip().lower() in PLACEHOLDERS:
                continue
            cat, cwe = category_of(p["cwes"])
            if not cat or len(quota[cat]) >= pos_counts[cat] * 2:
                continue
            if p["ssvc"] in ("active", "poc"):
                continue
            basis = ("not in CISA KEV; CISA SSVC exploitation = none" if p["ssvc"] == "none"
                     else "not in CISA KEV; no CISA SSVC exploitation signal")
            quota[cat].append(make_row(cve, p, cat, cwe, "non_vulnerable", basis))
        print(f"[neg] round {rnd_i+1}: total={sum(len(v) for v in quota.values())}")

    neg_rows = []
    year_of = lambda r: int(r["vuln_id"].split("-")[1])
    for cat, lst in quota.items():
        lst.sort(key=lambda r: (not r["label_basis"].endswith("= none"), rnd.random()))
        pool, chosen = list(lst), []
        for py in sorted(year_of(r) for r in pos_rows if r["vuln_type"] == cat):
            if not pool:
                break
            best = min(pool, key=lambda r: (abs(year_of(r) - py), not r["label_basis"].endswith("= none")))
            pool.remove(best)
            chosen.append(best)
        neg_rows += chosen
        print(f"[neg] {cat}: {len(chosen)}/{pos_counts[cat]}")

    rows = pos_rows + neg_rows

    # تعويض أي اسم منتج ناقص بدون توقف البرنامج
    kev_by_id = {v["cveID"]: v for v in kev}
    for r in rows:
        if r["affected_component"].strip().lower() in PLACEHOLDERS:
            if r["vuln_id"] in kev_by_id:
                k = kev_by_id[r["vuln_id"]]
                r["affected_component"] = f"{k['vendorProject']} {k['product']}".strip()[:120]
            elif r["vuln_id"] in COMPONENT_OVERRIDES:
                r["affected_component"] = COMPONENT_OVERRIDES[r["vuln_id"]]
            else:
                r["affected_component"] = "Generic Software"

    rnd.shuffle(rows)

    # تقسيم 80% Train و 20% Validation متوازن لكل نوع
    groups = {}
    for r in rows:
        groups.setdefault((r["vuln_type"], r["ground_truth"]), []).append(r)
    for g in groups.values():
       n = len(g)
       n_val = max(1, round(n * 0.15))
       n_test = max(1, round(n * 0.15))
       for i, r in enumerate(g):
         if i < n_test:
            r["split"] = "test"
         elif i < n_test + n_val:
            r["split"] = "validation"
         else:
            r["split"] = "train"

    rnd.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["case_id"] = f"CASE-{i:04d}"

    full_cols = ["case_id", "vuln_id", "vuln_type", "description", "severity", "cvss_score",
                 "affected_component", "evidence", "ground_truth", "discovery_status", "label_basis", "split"]
    agent_cols = [c for c in full_cols if c not in ("ground_truth", "label_basis")]
    truth_cols = ["case_id", "vuln_id", "ground_truth", "label_basis"]

    def dump(name, cols):
        with open(os.path.join(out_dir, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    dump("vulnerabilities.csv", full_cols)
    dump("agent_view.csv", agent_cols)
    dump("ground_truth.csv", truth_cols)
    print(f"\nWrote {len(rows)} rows ({len(pos_rows)} vulnerable / {len(neg_rows)} non_vulnerable) to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) >= 4:
        main(*sys.argv[1:4])
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        main(os.path.join(here, "kev.json"), os.path.join(here, "cve_cache"), os.path.join(here, "data"))