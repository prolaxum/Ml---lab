def compute_dispersion(df):

    columns = ['math score','reading score','writing score']

    print("\n--- Dispersion Measures ---")

    for col in columns:

        print(f"\n{col}")

        print("Minimum:", df[col].min())
        print("Maximum:", df[col].max())
        print("Sum:", df[col].sum())
        print("Variance:", df[col].var())
        print("Standard Deviation:", df[col].std())