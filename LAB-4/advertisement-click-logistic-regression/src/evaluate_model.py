from sklearn.metrics import classification_report
from sklearn.model_selection import KFold, cross_val_score
import numpy as np

def evaluate(model, X, y):

    y_pred = model.predict(X)

    print("\nClassification Report:\n")
    print(classification_report(y, y_pred))


def kfold_validation(model, X, y):

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_val_score(model, X, y, cv=kfold)

    print("\nK-Fold Scores:", scores)
    print("Mean Accuracy:", np.mean(scores))