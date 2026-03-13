import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

# load dataset
df = pd.read_csv("data/breast_cancer.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# models
dt = DecisionTreeClassifier()
nb = GaussianNB()

dt.fit(X_train, y_train)
nb.fit(X_train, y_train)

# predictions
dt_pred = dt.predict(X_test)
nb_pred = nb.predict(X_test)

# probabilities for ROC
dt_prob = dt.predict_proba(X_test)[:,1]
nb_prob = nb.predict_proba(X_test)[:,1]

# ---------------------------
# 1️⃣ Accuracy Bar Chart
# ---------------------------

train_acc = [
    accuracy_score(y_train, dt.predict(X_train)),
    accuracy_score(y_train, nb.predict(X_train))
]

test_acc = [
    accuracy_score(y_test, dt_pred),
    accuracy_score(y_test, nb_pred)
]

models = ["Decision Tree", "Naive Bayes"]

plt.figure()
plt.bar(models, train_acc, label="Train Accuracy")
plt.bar(models, test_acc, label="Test Accuracy")
plt.title("Model Accuracy Comparison")
plt.legend()

plt.savefig("outputs/accuracy_comparison.png")
plt.close()

# ---------------------------
# 2️⃣ ROC Curve Comparison
# ---------------------------

fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_prob)
fpr_nb, tpr_nb, _ = roc_curve(y_test, nb_prob)

plt.figure()

plt.plot(fpr_dt, tpr_dt, label="Decision Tree")
plt.plot(fpr_nb, tpr_nb, label="Naive Bayes")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.savefig("outputs/roc_curve_comparison.png")
plt.close()

# ---------------------------
# 3️⃣ Confusion Matrix Heatmaps
# ---------------------------

cm_dt = confusion_matrix(y_test, dt_pred)
cm_nb = confusion_matrix(y_test, nb_pred)

fig, ax = plt.subplots(1,2, figsize=(10,4))

sns.heatmap(cm_dt, annot=True, fmt="d", ax=ax[0])
ax[0].set_title("Decision Tree")

sns.heatmap(cm_nb, annot=True, fmt="d", ax=ax[1])
ax[1].set_title("Naive Bayes")

plt.savefig("outputs/confusion_matrix_comparison.png")
plt.close()

print("All visualizations saved in outputs folder")