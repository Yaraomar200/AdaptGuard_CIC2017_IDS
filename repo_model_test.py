import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from utils import load_data, SplitData, AE_classifier

splitter = SplitData(dataset='unsw')
x_train, y_train = splitter.transform(load_data("CIC_pre_data/CICTrain.csv"), labels='label')
x_test, y_test = splitter.transform(load_data("CIC_pre_data/CICTest.csv"), labels='label')

x_train, y_train = torch.FloatTensor(x_train), torch.FloatTensor(y_train.values)
x_test, y_test = torch.FloatTensor(x_test), torch.FloatTensor(y_test.values)

model = AE_classifier(78)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.BCELoss()
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True)

for epoch in range(5):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        _, _, out = model(xb)
        loss = loss_fn(out.squeeze(), yb)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        _, _, out = model(x_test)
        pred = (out.squeeze() > 0.5).float()
    print("round", epoch, "accuracy:", (pred == y_test).float().mean().item(),
          "share predicted attack:", pred.mean().item())