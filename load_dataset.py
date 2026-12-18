#!/usr/bin/env python3
"""
Ready-to-use loader for the mined dataset (Phase 1b). Needs only numpy + pandas.

    from load_dataset import load_xy, load_agent_view, load_labels

    d = load_xy()                       # recommended 24-feature state vector
    d["X_train"], d["y_train"]          # 80 cases   (y: 1 = vulnerable, 0 = non_vulnerable)
    d["X_val"],   d["y_val"]            # 20 cases
    d["feature_names"], d["case_ids_train"], d["case_ids_val"]

    load_xy("all")                      # all 35 features (adds 11 description-keyword features: shortcut risk)
    load_xy(["cvss_norm", "pr_ord"])    # any custom subset

Label rules for the RL environment:
  * load_agent_view()  -> what the agent may see (no label).
  * load_labels()      -> {case_id: 0/1}; ONLY the environment's reward function may call this.
"""
import json, os
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_MINING = os.path.join(_HERE, "mining")


def load_schema():
    with open(os.path.join(_MINING, "feature_schema.json")) as f:
        return json.load(f)


def load_xy(feature_set="default"):
    schema = load_schema()
    if feature_set == "default":
        names = schema["recommended_default"]
    elif feature_set == "all":
        names = [f["name"] for f in schema["features"]]
    else:
        names = list(feature_set)
        unknown = set(names) - {f["name"] for f in schema["features"]}
        if unknown:
            raise KeyError(f"unknown features: {sorted(unknown)}")
    F = pd.read_csv(os.path.join(_MINING, "features.csv"))
    L = pd.read_csv(os.path.join(_MINING, "labels.csv"))
    assert (F["case_id"].values == L["case_id"].values).all(), "features/labels out of order"
    out = {"feature_names": names}
    for tag, split in (("train", "train"), ("val", "validation"), ("test", "test")):
        m = (F["split"] == split).to_numpy()
        out[f"X_{tag}"] = F.loc[m, names].to_numpy(dtype=np.float32)
        out[f"y_{tag}"] = L.loc[m, "y"].to_numpy(dtype=np.int64)
        out[f"case_ids_{tag}"] = F.loc[m, "case_id"].tolist()
    return out


def load_agent_view():
    """Observable fields only (no ground_truth / label_basis). keep_default_na=False so text like 'n/a' stays text."""
    return pd.read_csv(os.path.join(_HERE, "data", "agent_view.csv"), keep_default_na=False)


def load_labels():
    """ENVIRONMENT ONLY. Never expose this to the agent."""
    L = pd.read_csv(os.path.join(_MINING, "labels.csv"))
    return dict(zip(L["case_id"], L["y"].astype(int)))


if __name__ == "__main__":
    for fs in ("default", "all"):
        d = load_xy(fs)
        print(f"{fs:8s} X_train {d['X_train'].shape}  X_val {d['X_val'].shape}  "
              f"y_train mean {d['y_train'].mean():.2f}  y_val mean {d['y_val'].mean():.2f}  "
              f"range [{d['X_train'].min():.1f}, {d['X_train'].max():.1f}]")
    print("agent_view columns:", list(load_agent_view().columns))
