import pandas as pd

df = pd.read_csv("data/StudentsPerformance.csv")

print("Dataset size before cleaning:", df.shape)

df_clean = df.dropna()

print("Dataset size after cleaning:", df_clean.shape)