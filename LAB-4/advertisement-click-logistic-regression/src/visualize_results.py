import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.metrics import precision_recall_curve


def plot_confusion(y_test, y_pred):

    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("outputs/confusion_matrix.png")
    plt.close()


def plot_roc(model, X_test, y_test):

    probs = model.predict_proba(X_test)[:,1]

    fpr, tpr, _ = roc_curve(y_test, probs)

    roc_auc = auc(fpr, tpr)

    plt.figure()

    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")
    plt.legend()

    plt.savefig("outputs/roc_curve.png")
    plt.close()


def plot_precision_recall(model, X_test, y_test):

    probs = model.predict_proba(X_test)[:,1]

    precision, recall, _ = precision_recall_curve(y_test, probs)

    plt.figure()

    plt.plot(recall, precision)

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("Precision Recall Curve")

    plt.savefig("outputs/precision_recall_curve.png")
    plt.close()


def plot_predicted_vs_actual(y_test, y_pred):

    df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
    })

    plt.figure(figsize=(6,6))

    sns.scatterplot(x="Actual", y="Predicted", data=df)

    plt.title("Predicted vs Actual")

    plt.savefig("outputs/predicted_vs_actual.png")

    plt.close()