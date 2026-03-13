from src.data_loader import load_data
from src.train_model import train_model
from src.evaluate_model import evaluate


def main():

    X_train, X_test, y_train, y_test = load_data()

    model = train_model(X_train, y_train)

    evaluate(model, X_test, y_test)


if __name__ == "__main__":
    main()