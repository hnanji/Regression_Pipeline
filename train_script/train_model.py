

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


def main(data_path):
    # Load dataset
    data = pd.read_csv(data_path)

    # Split features and target
    X = data.drop("target", axis=1)
    y = data["target"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Logistic Regression model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # model registration with AML can be integrated here
    print("Model training complete!")


if __name__ == "__main__":
    import sys
    data_path = sys.argv[1]
    main(data_path)

