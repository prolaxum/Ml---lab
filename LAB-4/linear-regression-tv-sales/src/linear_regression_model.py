import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Load dataset
df = pd.read_csv("data/TvMarketing.csv")

X = df[['TV']]
y = df['Sales']

# ---------------------
# b) Visualize Data
# ---------------------

plt.scatter(X, y)
plt.xlabel("TV Budget")
plt.ylabel("Sales")
plt.title("TV Budget vs Sales")

plt.savefig("outputs/data_visualization.png")
plt.show()

# ---------------------
# c) Train Test Split
# ---------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ---------------------
# d) Train Linear Regression
# ---------------------

model = LinearRegression()

model.fit(X_train, y_train)

b0 = model.intercept_
b1 = model.coef_[0]

print("Intercept (b0):", b0)
print("Slope (b1):", b1)

# ---------------------
# Best Fit Line
# ---------------------

plt.scatter(X_train, y_train)

plt.plot(X_train, model.predict(X_train), color='red')

plt.xlabel("TV Budget")
plt.ylabel("Sales")
plt.title("Regression Line")

plt.savefig("outputs/regression_line.png")
plt.show()

# ---------------------
# e) Actual vs Predicted
# ---------------------

y_pred = model.predict(X_test)

comparison = pd.DataFrame({
    "Actual Sales": y_test,
    "Predicted Sales": y_pred
})

print(comparison)

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.savefig("outputs/actual_vs_predicted.png")
plt.show()

# ---------------------
# f) RMSE and R2
# ---------------------

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("R2 Score:", r2)