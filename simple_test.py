import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("CIC_pre_data/CICTrain.csv")
test = pd.read_csv("CIC_pre_data/CICTest.csv")

x_train = train.drop(columns=["label"])
x_test = test.drop(columns=["label"])
print("biggest number in the data:", x_train.max().max())

scaler = MinMaxScaler().fit(x_train)
model = LogisticRegression(max_iter=1000)
model.fit(scaler.transform(x_train), train["label"])
print("accuracy:", model.score(scaler.transform(x_test), test["label"]))