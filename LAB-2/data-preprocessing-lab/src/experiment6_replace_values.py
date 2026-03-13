import pandas as pd

df = pd.read_csv("data/StudentsPerformance.csv")

# replace inconsistent gender values
df['gender'] = df['gender'].replace({
    'M': 'Male',
    'F': 'Female'
})

print("Unique gender values after replacement:")
print(df['gender'].unique())