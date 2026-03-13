import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/co2_emission_cars.csv")

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(10,5))

plt.subplot(1,3,1)
sns.boxplot(y=df['engine_cc'])
plt.title("Engine CC")

plt.subplot(1,3,2)
sns.boxplot(y=df['vehicle_weight'])
plt.title("Vehicle Weight")

plt.subplot(1,3,3)
sns.boxplot(y=df['co2_g_km'])
plt.title("CO2 Emission")

plt.tight_layout()

plt.savefig("outputs/boxplots.png")
plt.show()