import pandas as pd
import os

url = "https://raw.githubusercontent.com/Yashappin/Machine-Learning/master/TvMarketing.csv"

os.makedirs("data", exist_ok=True)

df = pd.read_csv(url)

df.to_csv("data/TvMarketing.csv", index=False)

print("Dataset downloaded successfully!")