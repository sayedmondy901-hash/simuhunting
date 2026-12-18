#!/usr/bin/env python3
"""
Phase 1b - data mining on the vulnerability dataset.

Input : data/agent_view.csv  (observable columns)  +  data/ground_truth.csv (labels)
Output: mining/features.csv          numeric state vector per case (NO label inside)
        mining/labels.csv            y per case (kept separate on purpose)
        mining/feature_schema.json   ordered feature list, groups, ranges, descriptions
        mining/results.json          every number quoted in the report
        mining/figures/*.png         EDA + baseline charts

Usage:  python3 -I mine_dataset.py [project_dir]      (default: .)
"""
import json, os, re, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")
SEED = 0
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(ROOT, "mining")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

CATEGORIES = ["SQL Injection", "Cross-Site Scripting", "Path Traversal", "Access Control / IDOR",
              "Authentication Weakness", "Command Injection", "Code Injection",
              "Insecure Deserialization", "SSRF", "Unrestricted File Upload"]

# ------------------------------------------------------------------ load
agent = pd.read_csv(os.path.join(ROOT, "data", "agent_view.csv"), keep_default_na=False)   # keep text like "n/a" as text
truth = pd.read_csv(os.path.join(ROOT, "data", "ground_truth.csv"), keep_default_na=False)
df = agent.merge(truth[["case_id", "ground_truth"]], on="case_id", validate="one_to_one")
df["y"] = (df["ground_truth"] == "vulnerable").astype(int)
assert len(df) > 0 and df["y"].sum() > 0

# ------------------------------------------------------------------ parse evidence
def grab(pattern, text, cast=str):
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"cannot parse '{pattern}' from: {text}")
    return cast(m.group(1).strip())

ev = df["evidence"]
df["cwe"] = ev.map(lambda t: grab(r"Weakness (CWE-\d+)", t))
df["av"] = ev.map(lambda t: grab(r"attack vector: ([a-z ]+);", t))
df["ac"] = ev.map(lambda t: grab(r"complexity: (\w+);", t))
df["pr"] = ev.map(lambda t: grab(r"privileges required: (\w+);", t))
df["ui"] = ev.map(lambda t: grab(r"user interaction: (\w+);", t))
cia = ev.map(lambda t: re.search(r"impact C/I/A: ([NLH])/([NLH])/([NLH])", t).groups())
df["c_imp"], df["i_imp"], df["a_imp"] = [cia.map(lambda g, k=k: g[k]) for k in range(3)]
df["ref_count"] = ev.map(lambda t: grab(r"(\d+) public references", t, int))
reftypes = ev.map(lambda t: (re.search(r"reference types: (.+)$", t) or [None, ""])[1])

# ------------------------------------------------------------------ features
LVL = {"N": 0.0, "L": 0.5, "H": 1.0}
AV = {"physical": 0.0, "local": 1 / 3, "adjacent network": 2 / 3, "network": 1.0}
PR = {"none": 0.0, "low": 0.5, "high": 1.0}
SEV = {"None": 0, "Low": 1, "Medium": 2, "High": 3, "Critical": 4}

F, SCHEMA = pd.DataFrame({"case_id": df["case_id"], "split": df["split"]}), []

def add(name, values, group, desc, kind="float"):
    F[name] = np.asarray(values, dtype=float)
    SCHEMA.append(dict(name=name, group=group, kind=kind, description=desc,
                       min=float(F[name].min()), max=float(F[name].max())))

add("cvss_norm", df["cvss_score"] / 10, "cvss", "CVSS v3 base score / 10")
add("severity_ord", df["severity"].map(SEV) / 4, "cvss", "Severity band ordinal (Low=.25 ... Critical=1)")
add("av_ord", df["av"].map(AV), "vector", "Attack vector: physical 0, local .33, adjacent .67, network 1")
add("ac_low", (df["ac"] == "low").astype(int), "vector", "1 if attack complexity is low", "binary")
add("pr_ord", df["pr"].map(PR), "vector", "Privileges required: none 0, low .5, high 1")
add("ui_required", (df["ui"] == "required").astype(int), "vector", "1 if user interaction is required", "binary")
add("conf_imp", df["c_imp"].map(LVL), "vector", "Confidentiality impact N/L/H -> 0/.5/1")
add("integ_imp", df["i_imp"].map(LVL), "vector", "Integrity impact N/L/H -> 0/.5/1")
add("avail_imp", df["a_imp"].map(LVL), "vector", "Availability impact N/L/H -> 0/.5/1")
add("ref_count_norm", df["ref_count"].clip(upper=20) / 20, "refs", "Public reference count, capped at 20, /20")
for tag, col in [("patch", "has_ref_patch"), ("vendor-advisory", "has_ref_vendor_advisory"),
                 ("exploit", "has_ref_exploit"), ("third-party-advisory", "has_ref_third_party")]:
    add(col, reftypes.map(lambda s, t=tag: int(t in s.split(", "))), "refs", f"1 if a reference is tagged '{tag}'", "binary")
for i, cat in enumerate(CATEGORIES):
    add("cat_" + re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_"), (df["vuln_type"] == cat).astype(int),
        "category", f"1 if vulnerability type is {cat}", "binary")

KW = {
    "kw_unauthenticated": r"unauthenticated", "kw_authenticated": r"(?<!un)authenticated",
    "kw_remote": r"\bremote", "kw_wordpress_plugin": r"wordpress|plugin",
    "kw_na_through": r"n/a through", "kw_arbitrary_exec": r"arbitrary (code|command)",
    "kw_stored": r"\bstored\b", "kw_reflected": r"\breflected\b",
    "kw_version_range": r"\b(before|prior to|through|and earlier|up to)\b", "kw_admin": r"\badmin",
}
low = df["description"].str.lower()
for name, rx in KW.items():
    add(name, low.str.contains(rx, regex=True).astype(int), "text", f"description matches /{rx}/", "binary")
add("desc_len_norm", df["description"].str.len().clip(upper=400) / 400, "text", "Description length / 400")

FEATURES = [s["name"] for s in SCHEMA]
GROUPS = {g: [s["name"] for s in SCHEMA if s["group"] == g] for g in ["cvss", "vector", "refs", "category", "text"]}
STRUCT = [f for g in ("cvss", "vector", "refs", "category") for f in GROUPS[g]]
y = df["y"].to_numpy()
X_all, X_struct = F[FEATURES].to_numpy(), F[STRUCT].to_numpy()
assert not F[FEATURES].isna().any().any()

F.to_csv(os.path.join(OUT, "features.csv"), index=False)
df[["case_id", "split", "y", "ground_truth"]].rename(columns={"ground_truth": "label"}).to_csv(
    os.path.join(OUT, "labels.csv"), index=False)
json.dump(dict(
    n_features=len(FEATURES), groups=GROUPS, features=SCHEMA, label_encoding={"vulnerable": 1, "non_vulnerable": 0},
    recommended_default=[f for g in ("cvss", "vector", "refs", "category") for f in GROUPS[g]],
    optional_leaky=GROUPS["text"],
    notes={"recommended_default": "24 features: CVSS, attack-vector metrics, reference flags, one-hot category. Use as the base state vector.",
           "optional_leaky": "11 keyword/length features from the description. They add accuracy partly through wording shortcuts "
                             "(e.g. WordPress-plugin boilerplate appears only in non_vulnerable cases). Use for ablations, not as the default.",
           "scaling": "All features are already in [0, 1]; no further scaling needed for an RL observation space (Box(0,1))."}),
    open(os.path.join(OUT, "feature_schema.json"), "w"), indent=2)

R = {"n": len(df), "n_features": len(FEATURES), "groups": {g: len(v) for g, v in GROUPS.items()}}

# ------------------------------------------------------------------ EDA / association with label
R["cvss_by_label"] = {k: dict(mean=round(float(g.mean()), 2), median=float(g.median()), min=float(g.min()), max=float(g.max()))
                      for k, g in df.groupby("ground_truth")["cvss_score"]}
R["severity_by_label"] = pd.crosstab(df["severity"], df["ground_truth"]).to_dict()
R["split_by_label"] = pd.crosstab(df["split"], df["ground_truth"]).to_dict()
for col in ("av", "pr", "ac", "ui"):
    R[f"{col}_by_label"] = pd.crosstab(df[col], df["ground_truth"]).to_dict()
R["has_ref_exploit_by_label"] = pd.crosstab(F["has_ref_exploit"], df["ground_truth"]).to_dict()
R["ref_count_by_label"] = {k: dict(mean=round(float(g.mean()), 1), median=float(g.median())) for k, g in df.groupby("ground_truth")["ref_count"]}

assoc = []
for f in FEATURES:
    v = F[f].to_numpy()
    if v.std() == 0:
        continue
    auc = roc_auc_score(y, v)
    if set(np.unique(v)) <= {0.0, 1.0}:
        tbl = [[int(((v == 1) & (y == 1)).sum()), int(((v == 1) & (y == 0)).sum())],
               [int(((v == 0) & (y == 1)).sum()), int(((v == 0) & (y == 0)).sum())]]
        p = stats.fisher_exact(tbl)[1]; test = "fisher"
    else:
        p = stats.mannwhitneyu(v[y == 1], v[y == 0]).pvalue; test = "mann-whitney"
    assoc.append(dict(feature=f, auc=round(float(auc), 3), strength=round(abs(auc - 0.5) * 2, 3),
                      p_value=float(p), test=test, mean_vuln=round(float(v[y == 1].mean()), 3), mean_non=round(float(v[y == 0].mean()), 3)))
assoc.sort(key=lambda d: -d["strength"])
R["single_feature_assoc"] = assoc
R["shortcut_flags"] = [a["feature"] for a in assoc if a["auc"] >= 0.75 or a["auc"] <= 0.25]
# "pure rule" shortcuts: a binary feature that never fires in one class but fires in >=5 cases of the other.
# Rare-but-perfect rules barely move AUC, so they need their own check.
R["pure_rules"] = []
for f in FEATURES:
    v = F[f].to_numpy()
    if set(np.unique(v)) <= {0.0, 1.0}:
        n1, n0 = int(((v == 1) & (y == 1)).sum()), int(((v == 1) & (y == 0)).sum())
        if (n1 == 0 and n0 >= 5) or (n0 == 0 and n1 >= 5):
            R["pure_rules"].append(dict(feature=f, fires_in_vulnerable=n1, fires_in_non_vulnerable=n0,
                                        implies="non_vulnerable" if n1 == 0 else "vulnerable"))

# top description terms (smoothed log-odds)
cv = CountVectorizer(binary=True, min_df=4, stop_words="english", ngram_range=(1, 2))
M = cv.fit_transform(df["description"]); terms = np.array(cv.get_feature_names_out())
a, b = np.asarray(M[y == 1].sum(0)).ravel(), np.asarray(M[y == 0].sum(0)).ravel()
n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
lo = np.log((a + 1) / (n_pos - a + 1)) - np.log((b + 1) / (n_neg - b + 1))
order = np.argsort(lo)
R["top_terms_vulnerable"] = [dict(term=terms[i], vuln=int(a[i]), non=int(b[i])) for i in order[::-1][:12]]
R["top_terms_non_vulnerable"] = [dict(term=terms[i], vuln=int(a[i]), non=int(b[i])) for i in order[:12]]

# ------------------------------------------------------------------ baselines
cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
SCORING = {"acc": "accuracy", "f1": "f1", "auc": "roc_auc"}
train_mask, val_mask = (df["split"] == "train").to_numpy(), (df["split"] == "validation").to_numpy()

def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=1)

MODELS = {
    "majority class":               (DummyClassifier(strategy="most_frequent"), X_struct),
    "CVSS threshold (stump)":       (DecisionTreeClassifier(max_depth=1, random_state=SEED), F[["cvss_norm"]].to_numpy()),
    "Logistic reg. (structured)":   (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), X_struct),
    "Random forest (structured)":   (rf(), X_struct),
    "Random forest (all features)": (rf(), X_all),
    "TF-IDF description only":      (make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                                   LogisticRegression(C=10, max_iter=2000)), df["description"].to_numpy()),
    "TF-IDF component name only":   (make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                                                   LogisticRegression(C=10, max_iter=2000)), df["affected_component"].to_numpy()),
}
R["baselines"] = {}
for name, (model, X) in MODELS.items():
    cvres = cross_validate(model, X, y, cv=cv_rep, scoring=SCORING)
    model.fit(X[train_mask], y[train_mask]); pred = model.predict(X[val_mask])
    R["baselines"][name] = dict(
        cv_acc=round(float(cvres["test_acc"].mean()), 3), cv_acc_sd=round(float(cvres["test_acc"].std()), 3),
        cv_f1=round(float(cvres["test_f1"].mean()), 3), cv_auc=round(float(np.nanmean(cvres["test_auc"])), 3),
        val_acc=round(float(accuracy_score(y[val_mask], pred)), 3), val_f1=round(float(f1_score(y[val_mask], pred)), 3))
    print(f"{name:32s} CV acc {R['baselines'][name]['cv_acc']:.3f} +- {R['baselines'][name]['cv_acc_sd']:.3f} | val acc {R['baselines'][name]['val_acc']:.2f}")

# ablation: drop one feature group from the all-feature forest
R["ablation_rf_all"] = {}
for g, cols in GROUPS.items():
    keep = [i for i, f in enumerate(FEATURES) if f not in cols]
    res = cross_validate(rf(), X_all[:, keep], y, cv=cv_rep, scoring={"acc": "accuracy"})
    R["ablation_rf_all"][f"without {g}"] = round(float(res["test_acc"].mean()), 3)
only_text = cross_validate(rf(), F[GROUPS["text"]].to_numpy(), y, cv=cv_rep, scoring={"acc": "accuracy"})
R["ablation_rf_all"]["text keywords only"] = round(float(only_text["test_acc"].mean()), 3)

# forest importances (all features, fit on everything - interpretation only)
imp = rf().fit(X_all, y).feature_importances_
R["rf_importance_top"] = [dict(feature=FEATURES[i], importance=round(float(imp[i]), 3)) for i in np.argsort(-imp)[:10]]

# readable rules + clusters (interpretation only)
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=SEED).fit(X_struct, y)
R["tree_rules"] = export_text(tree, feature_names=STRUCT, class_names=["non_vulnerable", "vulnerable"])
Z = StandardScaler().fit_transform(X_struct)
km = KMeans(n_clusters=4, n_init=20, random_state=SEED).fit(Z)
cl = []
for k in range(4):
    m = km.labels_ == k
    cl.append(dict(cluster=k, size=int(m.sum()), pct_vulnerable=round(float(y[m].mean() * 100), 1),
                   cvss=round(float(df.loc[m, "cvss_score"].mean()), 2), pr_none_pct=round(float((df.loc[m, "pr"] == "none").mean() * 100), 1),
                   top_types=df.loc[m, "vuln_type"].value_counts().head(2).to_dict()))
R["clusters"] = cl

json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=2, default=str)

# ------------------------------------------------------------------ figures (static, light surface)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C_V, C_N, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})

def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

# Fig 1: CVSS distribution + profile of exploited vs not
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
bins = np.arange(3.5, 10.6, 0.5)
axs[0].hist([df.loc[y == 0, "cvss_score"], df.loc[y == 1, "cvss_score"]], bins=bins, color=[C_N, C_V], edgecolor="white", linewidth=1.5)
axs[0].set_title("CVSS score distribution", loc="left", fontsize=11); axs[0].set_xlabel("CVSS v3 base score"); axs[0].set_ylabel("cases"); style(axs[0])
axs[0].legend(["non_vulnerable (n=50)", "vulnerable (n=50)"], frameon=False, loc="upper left")
prof = {"No\nprivileges\nrequired": (df["pr"] == "none"), "Network\nattack\nvector": (df["av"] == "network"),
        "Low attack\ncomplexity": (df["ac"] == "low"), "No user\ninteraction": (df["ui"] == "none"),
        "High\nintegrity\nimpact": (df["i_imp"] == "H"), "Vendor\nadvisory\nreference": F["has_ref_vendor_advisory"] == 1}
xs = np.arange(len(prof)); w = 0.36
pv = [m[y == 1].mean() * 100 for m in prof.values()]; pn = [m[y == 0].mean() * 100 for m in prof.values()]
axs[1].bar(xs - w / 2 - 0.02, pn, w, color=C_N, label="non_vulnerable"); axs[1].bar(xs + w / 2 + 0.02, pv, w, color=C_V, label="vulnerable")
for x, a_, b_ in zip(xs, pn, pv):
    axs[1].text(x - w / 2 - 0.02, a_ + 1.5, f"{a_:.0f}", ha="center", fontsize=8, color=INK2)
    axs[1].text(x + w / 2 + 0.02, b_ + 1.5, f"{b_:.0f}", ha="center", fontsize=8, color=INK2)
axs[1].set_xticks(xs); axs[1].set_xticklabels(list(prof.keys()), fontsize=8); axs[1].set_ylim(0, 105)
axs[1].set_ylabel("% of class"); axs[1].set_title("Technical profile by class", loc="left", fontsize=11); style(axs[1])
axs[1].legend(frameon=False, loc="upper right", ncols=2, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_eda_overview.png"), dpi=160); plt.close(fig)

# Fig 2: baselines + strongest single-feature signals
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
names = list(R["baselines"].keys())[::-1]
acc = [R["baselines"][n]["cv_acc"] * 100 for n in names]; sd = [R["baselines"][n]["cv_acc_sd"] * 100 for n in names]
axs[0].barh(names, acc, xerr=sd, color=C_V, height=0.55, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
axs[0].axvline(50, color=INK2, lw=1, ls="--"); axs[0].text(50.5, len(names) - 0.45, "chance", fontsize=8, color=INK2)
for i, (v, s_) in enumerate(zip(acc, sd)): axs[0].text(v + s_ + 2, i, f"{v:.0f}%", va="center", fontsize=8, color=INK)
axs[0].set_xlim(0, 105); axs[0].set_xlabel("accuracy, 5-fold x10 repeated CV (bar = SD)")
axs[0].set_title("Baselines (100 cases)", loc="left", fontsize=11); axs[0].grid(axis="x", color=GRID, lw=0.8); axs[0].set_axisbelow(True)
top = assoc[:10][::-1]
axs[1].barh([t["feature"] for t in top], [t["auc"] for t in top], color=[C_V if t["auc"] >= 0.5 else C_N for t in top], height=0.55)
axs[1].axvline(0.5, color=INK2, lw=1, ls="--"); axs[1].set_xlim(0, 1)
for i, t in enumerate(top): axs[1].text(t["auc"] + (0.015 if t["auc"] >= 0.5 else -0.015), i, f"{t['auc']:.2f}", va="center",
                                        ha="left" if t["auc"] >= 0.5 else "right", fontsize=8, color=INK)
axs[1].set_xlabel("single-feature ROC AUC  (0.5 = no signal)\nblue: high value -> vulnerable\norange: high value -> non_vulnerable", fontsize=9); axs[1].set_title("Strongest single signals", loc="left", fontsize=11)
axs[1].grid(axis="x", color=GRID, lw=0.8); axs[1].set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_baselines_signals.png"), dpi=160); plt.close(fig)
print("done ->", OUT)
