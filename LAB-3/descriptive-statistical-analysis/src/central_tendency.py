def compute_central_tendency(df):

    columns = ['math score','reading score','writing score']

    print("\n--- Central Tendency ---")

    for col in columns:
        print(f"\n{col}")

        print("Mean:", df[col].mean())
        print("Median:", df[col].median())
        print("Mode:", df[col].mode()[0])