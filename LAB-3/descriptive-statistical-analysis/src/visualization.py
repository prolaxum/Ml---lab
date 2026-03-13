import matplotlib.pyplot as plt
import os

def create_visualizations(df):

    # create outputs folder if it doesn't exist
    os.makedirs("outputs", exist_ok=True)

    columns = ['math score','reading score','writing score']

    # -------- HISTOGRAMS --------
    for col in columns:

        plt.figure(figsize=(6,4))

        plt.hist(df[col], bins=20)

        plt.title(f"Histogram of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")

        filename = f"outputs/histogram_{col.replace(' ','_')}.png"

        plt.savefig(filename)

        print(f"Saved: {filename}")

        plt.close()


    # -------- BOXPLOT --------
    plt.figure(figsize=(6,4))

    df[columns].boxplot()

    plt.title("Boxplot of Scores")

    boxfile = "outputs/boxplot_scores.png"

    plt.savefig(boxfile)

    print(f"Saved: {boxfile}")

    plt.close()