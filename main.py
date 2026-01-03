from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train import train_model, save_model
from src.evaluate import evaluate_model

df = load_data("data/housing.csv")

X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

model = train_model(preprocessor, X_train, y_train)

metrics = evaluate_model(model, X_test, y_test)

print("Model training completed.")
print("Evaluation metrics:")
for k, v in metrics.items():
    print(f"{k}: {v:.2f}")

save_model(model)
print("Model saved to models/linear_regression.pkl")
