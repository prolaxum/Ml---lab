import pandas as pd
from sklearn.datasets import load_breast_cancer
import os

# load dataset
data = load_breast_cancer()

# convert to dataframe
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

# create data folder
os.makedirs("data", exist_ok=True)

# save dataset
df.to_csv("data/breast_cancer.csv", index=False)

print("Dataset downloaded and saved to data/breast_cancer.csv")