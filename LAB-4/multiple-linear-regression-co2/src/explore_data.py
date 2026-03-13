import pandas as pd

df = pd.read_csv("data/co2_emission_cars.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset info:")
print(df.info())

print("\nStatistics:")
print(df[['engine_cc','vehicle_weight','co2_g_km']].describe())

print("\nColumns:")
print(df.columns)