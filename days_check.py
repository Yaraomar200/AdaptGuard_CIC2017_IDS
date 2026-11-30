import pandas as pd
import glob, os

folder = r"C:\Users\yaram\SSF-Strategic-Selection-and-Forgetting\MachineLearningCVE"
for f in sorted(glob.glob(folder + r"\*.csv")):
    lab = pd.read_csv(f, usecols=lambda c: c.strip() == "Label")
    lab.columns = ["Label"]
    print(os.path.basename(f))
    print(lab["Label"].value_counts().to_string())
    print("-----")