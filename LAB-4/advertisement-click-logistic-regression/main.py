from src.load_data import load_dataset
from src.preprocess import preprocess_data
from src.eda import correlation_heatmap
from src.train_model import train_model
from src.evaluate_model import evaluate, kfold_validation
from src.visualize_results import (
    plot_confusion,
    plot_roc,
    plot_precision_recall,
    plot_predicted_vs_actual
)

# Load dataset
df = load_dataset("data/ad_click_dataset.csv")

# Exploratory Data Analysis
correlation_heatmap(df)

# Preprocess data
X, y = preprocess_data(df)

# Train logistic regression model
model, X_test, y_test = train_model(X, y)

# Evaluate model
evaluate(model, X_test, y_test)

# K-Fold Cross Validation
kfold_validation(model, X, y)

# Predictions
y_pred = model.predict(X_test)

# Visualizations
plot_confusion(y_test, y_pred)

plot_roc(model, X_test, y_test)

plot_precision_recall(model, X_test, y_test)

plot_predicted_vs_actual(y_test, y_pred)