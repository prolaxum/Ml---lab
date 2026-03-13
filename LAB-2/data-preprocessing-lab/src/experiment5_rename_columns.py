import pandas as pd

df = pd.read_csv("data/StudentsPerformance.csv")

df = df.rename(columns={
    "math score": "Math_Score",
    "reading score": "Reading_Score",
    "writing score": "Writing_Score"
})

print("Updated DataFrame:\n")
print(df.head())