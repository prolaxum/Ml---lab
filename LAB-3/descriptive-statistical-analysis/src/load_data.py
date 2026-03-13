import pandas as pd

def load_dataset(path):
    df = pd.read_csv(path)
    return df

def show_basic_info(df):
    print("\nFirst 5 Records:\n")
    print(df.head())

    print("\nDataset Info:\n")
    print(df.info())

    print("\nNumerical Columns:\n")
    print(df.select_dtypes(include=['int64','float64']).columns)

    print("\nCategorical Columns:\n")
    print(df.select_dtypes(include=['object']).columns)