import seaborn as sns
import matplotlib.pyplot as plt

def correlation_heatmap(df):

    # select only numeric columns
    numeric_df = df.select_dtypes(include=['int64', 'float64'])

    corr = numeric_df.corr()

    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, cmap="coolwarm")

    plt.title("Feature Correlation Heatmap")

    plt.savefig("outputs/heatmap.png")
    plt.close()