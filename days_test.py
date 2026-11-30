import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from utils import AE_classifier

old_train = pd.read_csv("CIC_days_data/CICOldTrain.csv")
old_test = pd.read_csv("CIC_days_data/CICOldTest.csv")
new_test = pd.read_csv("CIC_days_data/CICNewTest.csv")

scaler = MinMaxScaler().fit(old_train.drop(columns=["label"]))

def get(df):
    x = scaler.transform(df.drop(columns=["label"]))
    return torch.FloatTensor(x), torch.FloatTensor(df["label"].values)

x_train, y_train = get(old_train)
x_old, y_old = get(old_test)
x_new, y_new = get(new_test)

model = AE_classifier(78)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.BCELoss()
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True)

def check(x, y):
    model.eval()
    with torch.no_grad():
        _, _, out = model(x)
        pred = (out.squeeze() > 0.5).float()
    acc = (pred == y).float().mean().item()
    caught = pred[y == 1].mean().item()
    return round(acc, 3), round(caught, 3)

for epoch in range(5):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        _, _, out = model(xb)
        loss = loss_fn(out.squeeze(), yb)
        loss.backward()
        opt.step()
    print("round", epoch, "| old days:", check(x_old, y_old), "| new days:", check(x_new, y_new))