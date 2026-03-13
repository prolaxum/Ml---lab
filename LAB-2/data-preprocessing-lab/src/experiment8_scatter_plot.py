import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/StudentsPerformance.csv")

os.makedirs("outputs", exist_ok=True)

plt.scatter(df['math score'], df['reading score'])

plt.title("Math Score vs Reading Score")
plt.xlabel("Math Score")
plt.ylabel("Reading Score")

plt.savefig("outputs/scatter_plot.png")
plt.close()

print("Scatter plot saved")