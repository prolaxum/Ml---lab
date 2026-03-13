import pandas as pd

df = pd.read_csv("data/students.csv")

print("Statistical Summary:\n")
print(df.describe())