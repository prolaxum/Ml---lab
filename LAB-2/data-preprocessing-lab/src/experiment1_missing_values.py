import pandas as pd

df = pd.read_csv("data/StudentsPerformance.csv")

print("First 5 records\n")
print(df.head())

print("\nMissing values check")
print(df.isnull())

print("\nTotal missing values in each column")
print(df.isnull().sum())