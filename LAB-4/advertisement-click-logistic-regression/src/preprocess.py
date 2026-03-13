from sklearn.preprocessing import StandardScaler
import pandas as pd

def preprocess_data(df):

    # remove missing values
    df = df.dropna()

    # convert categorical to numeric
    df = pd.get_dummies(df, drop_first=True)

    # separate features and target
    X = df.drop("Clicked on Ad", axis=1)
    y = df["Clicked on Ad"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y