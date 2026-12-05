import pandas as pd
import glob, os

BASE = os.path.dirname(os.path.abspath(__file__))
folder = os.path.join(BASE, "MachineLearningCVE")
for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
    lab = pd.read_csv(f, usecols=lambda c: c.strip() == "Label")
    lab.columns = ["Label"]
    print(os.path.basename(f))
    print(lab["Label"].value_counts().to_string())
    print("-----")