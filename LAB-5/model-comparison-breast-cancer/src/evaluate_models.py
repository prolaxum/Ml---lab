import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("data/breast_cancer.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

dt = DecisionTreeClassifier()
nb = GaussianNB()

dt.fit(X_train, y_train)
nb.fit(X_train, y_train)

dt_pred = dt.predict(X_test)
nb_pred = nb.predict(X_test)

print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))

print("\nDecision Tree Report")
print(classification_report(y_test, dt_pred))

print("\nNaive Bayes Report")
print(classification_report(y_test, nb_pred))