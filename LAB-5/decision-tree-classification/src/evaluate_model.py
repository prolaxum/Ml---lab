import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, PrecisionRecallDisplay
from sklearn.model_selection import train_test_split

# load dataset
df = pd.read_csv("data/breast_cancer.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix")
print(cm)

# Plot confusion matrix
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")

# SAVE IMAGE HERE
plt.savefig("outputs/confusion_matrix.png")

plt.show()

# Classification Report
print("Classification Report")
print(classification_report(y_test, y_pred))