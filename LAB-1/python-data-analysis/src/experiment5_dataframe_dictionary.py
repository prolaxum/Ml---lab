import pandas as pd

data = {
    "Name": ["Aman","Simar","Rahul","Priya"],
    "Marks": [78,90,67,88]
}

df = pd.DataFrame(data)

print("DataFrame:\n")
print(df)

print("\nData Types:")
print(df.dtypes)