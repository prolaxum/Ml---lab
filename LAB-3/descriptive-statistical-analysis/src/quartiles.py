def compute_quartiles(df):

    columns = ['math score','reading score','writing score']

    print("\n--- Quartiles ---")

    for col in columns:

        q1 = df[col].quantile(0.25)
        q2 = df[col].quantile(0.50)
        q3 = df[col].quantile(0.75)

        print(f"\n{col}")

        print("Q1:", q1)
        print("Q2 (Median):", q2)
        print("Q3:", q3)