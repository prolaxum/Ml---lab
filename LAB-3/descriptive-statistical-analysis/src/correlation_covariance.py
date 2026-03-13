def compute_relationships(df):

    columns = ['math score','reading score','writing score']

    data = df[columns]

    print("\n--- Correlation Matrix ---\n")
    print(data.corr())

    print("\n--- Covariance Matrix ---\n")
    print(data.cov())