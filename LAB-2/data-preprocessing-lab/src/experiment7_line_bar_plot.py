import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/StudentsPerformance.csv")

os.makedirs("outputs", exist_ok=True)

# line plot
plt.plot(df['math score'])

plt.title("Math Score Trend")
plt.xlabel("Students")
plt.ylabel("Math Score")

plt.savefig("outputs/line_plot.png")
plt.close()

# bar plot
df['gender'].value_counts().plot(kind='bar')

plt.title("Gender Distribution")

plt.savefig("outputs/bar_plot.png")
plt.close()

print("Plots saved in outputs folder")