import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/co2_emission_cars.csv")

corr = df[['engine_cc','vehicle_weight','co2_g_km']].corr()

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.savefig("outputs/heatmap.png")
plt.show()