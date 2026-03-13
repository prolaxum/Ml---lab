import pandas as pd

df = pd.read_csv("data/students.csv")

print("First 5 rows:\n")
print(df.head())

print("\nLast 5 rows:\n")
print(df.tail())