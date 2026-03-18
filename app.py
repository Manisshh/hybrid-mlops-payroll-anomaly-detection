import mlflow.pyfunc
from fastapi import FastAPI
import pandas as pd
import requests

app = FastAPI()

model = mlflow.pyfunc.load_model("runs:/6c2b35513a594c1caf65d14b0171054d/model")

OLLAMA_URL = "http://localhost:11434/api/generate"

def get_explanation(data, prediction):
    prompt = f"""
    You are a payroll auditor.

    Given:
    basic = {data['basic']}
    bonus = {data['bonus']}
    deductions = {data['deductions']}
    net_salary = {data['net_salary']}

    The system predicted this is {'ANOMALY' if prediction==1 else 'NORMAL'}.

    Explain clearly WHY in 2-3 lines.
    """

    response = requests.post(OLLAMA_URL, json={
        "model": "tinyllama",
        "prompt": prompt,
        "stream": False
    })

    return response.json()["response"]

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    pred = int(model.predict(df)[0])

    explanation = get_explanation(data, pred)

    return {
        "anomaly": pred,
        "explanation": explanation
    }