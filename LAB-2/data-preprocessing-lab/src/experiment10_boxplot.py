import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/StudentsPerformance.csv")

os.makedirs("outputs", exist_ok=True)

plt.boxplot(df['math score'])

plt.title("Boxplot of Math Scores")

plt.savefig("outputs/boxplot.png")
plt.close()

print("Boxplot saved")