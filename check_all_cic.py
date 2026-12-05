import pandas as pd
import numpy as np
import glob, os

BASE = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(BASE, "MachineLearningCVE")
files = glob.glob(os.path.join(folder, "*.csv"))
print("files found:", len(files))

rows = 0
bad = 0
labels = pd.Series(dtype="int64")

for f in files:
    d = pd.read_csv(f)
    d.columns = d.columns.str.strip()
    feats = d.drop(columns=["Label"])
    rows += len(d)
    bad += (~np.isfinite(feats).all(axis=1)).sum()
    labels = labels.add(d["Label"].value_counts(), fill_value=0)

print("total rows:", rows)
print("rows with broken values:", bad)
print(labels)