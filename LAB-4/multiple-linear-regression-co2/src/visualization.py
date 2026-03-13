import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/co2_emission_cars.csv")

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
sns.scatterplot(x="engine_cc", y="co2_g_km", data=df)
plt.title("CO2 vs Engine CC")

plt.subplot(1,2,2)
sns.scatterplot(x="vehicle_weight", y="co2_g_km", data=df)
plt.title("CO2 vs Vehicle Weight")

plt.tight_layout()

plt.savefig("outputs/scatterplots.png")
plt.show()