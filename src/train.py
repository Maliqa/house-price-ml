from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
import joblib
import os


def train_model(preprocessor, X_train, y_train):
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)
    return model


def save_model(model, path="models/linear_regression.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
