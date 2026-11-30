import pandas as pd
import numpy as np
import glob, os
from sklearn.model_selection import train_test_split

# ---- settings you can change ----
OLD_DAYS = ["Monday", "Tuesday", "Wednesday"]
MAX_NORMAL = 15000
MAX_ATTACK = 20000
# ----------------------------------

folder = r"C:\Users\yaram\SSF-Strategic-Selection-and-Forgetting\MachineLearningCVE"
out = r"C:\Users\yaram\SSF-Strategic-Selection-and-Forgetting\CIC_days_data"
os.makedirs(out, exist_ok=True)

old_parts = []
new_parts = []

for f in sorted(glob.glob(folder + r"\*.csv")):
    name = os.path.basename(f)
    d = pd.read_csv(f)
    d.columns = d.columns.str.strip()
    feats = d.drop(columns=["Label"])
    d = d[np.isfinite(feats).all(axis=1)]

    keep = []
    for label, g in d.groupby("Label"):
        cap = MAX_NORMAL if label == "BENIGN" else MAX_ATTACK
        keep.append(g.sample(n=min(len(g), cap), random_state=1))
    part = pd.concat(keep)

    is_old = name.split("-")[0] in OLD_DAYS
    if is_old:
        old_parts.append(part)
    else:
        new_parts.append(part)
    print(name, "->", "OLD" if is_old else "NEW", len(part))


def finish(parts, tag):
    df = pd.concat(parts, ignore_index=True)
    names = df["Label"]
    df["label"] = (names != "BENIGN").astype(int)
    df = df.drop(columns=["Label"])
    cols = [c for c in df.columns if c != "label"]
    df[cols] = np.sign(df[cols]) * np.log1p(np.abs(df[cols]))
    train, test = train_test_split(df, test_size=0.2, stratify=names, random_state=1)
    train.to_csv(os.path.join(out, "CIC" + tag + "Train.csv"), index=False)
    test.to_csv(os.path.join(out, "CIC" + tag + "Test.csv"), index=False)
    print(tag, "train:", train.shape, "test:", test.shape)
    print(train["label"].value_counts())


finish(old_parts, "Old")
finish(new_parts, "New")