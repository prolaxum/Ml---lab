import pandas as pd

# load dataset
df = pd.read_csv("data/StudentsPerformance.csv")

# remove extra spaces in column names
df.columns = df.columns.str.strip()

print("Data types BEFORE conversion:\n")
print(df.dtypes)

# convert numerical columns
df['math score'] = df['math score'].astype(float)
df['reading score'] = df['reading score'].astype(float)
df['writing score'] = df['writing score'].astype(float)

print("\nData types AFTER conversion:\n")
print(df.dtypes)