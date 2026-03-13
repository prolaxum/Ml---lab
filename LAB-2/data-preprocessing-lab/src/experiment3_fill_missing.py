import pandas as pd

df = pd.read_csv("data/StudentsPerformance.csv")

print("Columns in dataset:")
print(df.columns)

df.columns = df.columns.str.strip()

if 'math score' in df.columns:
    df['math score'] = df['math score'].fillna(df['math score'].mean())

if 'reading score' in df.columns:
    df['reading score'] = df['reading score'].fillna(df['reading score'].median())

if 'gender' in df.columns:
    df['gender'] = df['gender'].fillna("Unknown")

print(df.head())