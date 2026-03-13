import pandas as pd

df = pd.read_csv("data/students.csv")

print("Dataset Info:\n")
print(df.info())

print("\nRows and Columns:", df.shape)

print("\nMissing Values:\n")
print(df.isnull().sum())