import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

# load dataset
df = pd.read_csv("data/breast_cancer.csv")

X = df.drop("target", axis=1)
y = df["target"]

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# models
dt_model = DecisionTreeClassifier()
nb_model = GaussianNB()

# train models
dt_model.fit(X_train, y_train)
nb_model.fit(X_train, y_train)

print("Both models trained successfully")