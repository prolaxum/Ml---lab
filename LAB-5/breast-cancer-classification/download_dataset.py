import pandas as pd
import os
from sklearn.datasets import load_breast_cancer

# create data folder if it does not exist
os.makedirs("data", exist_ok=True)

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

df = pd.concat([X, y], axis=1)

df.to_csv("data/breast_cancer.csv", index=False)

print("Dataset saved as data/breast_cancer.csv")