import joblib
import pandas as pd

def predict(input_dict):
    df = pd.DataFrame([input_dict])

    model_action = joblib.load("models/model_action.pkl")
    model_payoff = joblib.load("models/model_payoff.pkl")
    model_belief = joblib.load("models/model_belief.pkl")

    return {
        "predicted_action": model_action.predict(df)[0],
        "predicted_payoff": model_payoff.predict(df)[0],
        "predicted_belief": model_belief.predict(df)[0]
    }
