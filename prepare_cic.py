import pandas as pd
import numpy as np
import glob, os
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(BASE, "MachineLearningCVE")
out = os.path.join(BASE, "CIC_pre_data")
os.makedirs(out, exist_ok=True)
files = glob.glob(os.path.join(folder, "*.csv"))
# Pass 1: count every label in all files
counts = pd.Series(dtype="float64")
for f in files:
    lab = pd.read_csv(f, usecols=lambda c: c.strip() == "Label")
    lab.columns = ["Label"]
    counts = counts.add(lab["Label"].value_counts(), fill_value=0)

# How much of each label to keep
cap = {n: (60000 if n == "BENIGN" else 20000) for n in counts.index}
frac = {n: min(1.0, cap[n] / counts[n]) for n in counts.index}

# Pass 2: read each file, delete broken rows, take the sample
parts = []
for f in files:
    d = pd.read_csv(f)
    d.columns = d.columns.str.strip()
    feats = d.drop(columns=["Label"])
    d = d[np.isfinite(feats).all(axis=1)]
    keep = []
    for name, g in d.groupby("Label"):
        keep.append(g.sample(frac=frac[name], random_state=1))
    parts.append(pd.concat(keep))

df = pd.concat(parts, ignore_index=True)

# Make the 0/1 label, and keep the attack names separately
names = df["Label"]
df["label"] = (names != "BENIGN").astype(int)
df = df.drop(columns=["Label"])
feature_cols = [c for c in df.columns if c != "label"]
df[feature_cols] = np.sign(df[feature_cols]) * np.log1p(np.abs(df[feature_cols]))
# Split into train and test
train, test, n_train, n_test = train_test_split(
    df, names, test_size=0.2, stratify=names, random_state=1)

train.to_csv(os.path.join(out, "CICTrain.csv"), index=False)
test.to_csv(os.path.join(out, "CICTest.csv"), index=False)
n_train.to_csv(os.path.join(out, "CICTrain_names.csv"), index=False)
n_test.to_csv(os.path.join(out, "CICTest_names.csv"), index=False)

print("train:", train.shape)
print("test:", test.shape)
print("features:", train.shape[1] - 1)
print(train["label"].value_counts())