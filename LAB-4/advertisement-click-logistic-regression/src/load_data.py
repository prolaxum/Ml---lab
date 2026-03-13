import pandas as pd

def load_dataset(path):
    df = pd.read_csv(path)
    
    print("\nDataset Info:\n")
    print(df.info())

    print("\nFirst 5 Rows:\n")
    print(df.head())

    return df