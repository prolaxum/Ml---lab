import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/StudentsPerformance.csv")

os.makedirs("outputs", exist_ok=True)

plt.hist(df['math score'], bins=20)

plt.title("Math Score Distribution")
plt.xlabel("Math Score")
plt.ylabel("Frequency")

plt.savefig("outputs/histogram.png")
plt.close()

print("Histogram saved")