import pandas as pd
from sklearn.linear_model import LogisticRegression
import mlflow
import mlflow.sklearn

df = pd.read_csv("data/salary_data.csv")

X = df[["basic", "bonus", "deductions", "net_salary"]]
y = df["is_anomaly"]

mlflow.set_experiment("salary-anomaly")

with mlflow.start_run():
    model = LogisticRegression()
    model.fit(X, y)

    mlflow.log_param("model", "logistic_regression")
    mlflow.log_metric("accuracy", model.score(X, y))

    mlflow.sklearn.log_model(model, "model")

print("Training complete")