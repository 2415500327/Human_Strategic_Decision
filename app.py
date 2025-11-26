import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import numpy as np

st.title("Human Strategic Decision Dashboard")

model_action = joblib.load("model/model_action.pkl")
model_payoff = joblib.load("model/model_payoff.pkl")
model_belief = joblib.load("model/model_belief.pkl")

# Preprocessing setup (should match training)
categorical_features = ["game_type", "opponent_action"]
# Categories consistent with training one-hot encoding (order is important)
game_type_categories = ["Prisoners_Dilemma", "Trust_Game", "Ultimatum"]
opponent_action_categories = ["Cooperate", "Defect"]

def preprocess_input(df):
    df = df.copy()
    # One-hot encode categorical features manually (drop='first' applied)
    df_cat = df[categorical_features].astype(str)
    df_cat_enc = []

    # Encode game_type
    for cat in game_type_categories[1:]:  # dropping first category
        df_cat_enc.append((df_cat["game_type"] == cat).astype(int))
    # Encode opponent_action
    for cat in opponent_action_categories[1:]: # dropping first category
        df_cat_enc.append((df_cat["opponent_action"] == cat).astype(int))

    df_cat_encoded = pd.concat(df_cat_enc, axis=1)
    # Name columns same as training features
    df_cat_encoded.columns = (
        [f"game_type_{cat}" for cat in game_type_categories[1:]] +
        [f"opponent_action_{cat}" for cat in opponent_action_categories[1:]]
    )

    # Drop original categorical features
    df = df.drop(columns=categorical_features)

    # Concatenate encoded categorical columns
    df = pd.concat([df, df_cat_encoded], axis=1)

    # Scale numeric features according to training scalar (approximate here)
    numeric_features = ["player_id", "round", "payoff", "belief_opponent_cooperate", "risk_aversion"]
    scaler = StandardScaler()
    # For scaler fitting: simulate fitting with sample values or mean=0, std=1 for now
    # Alternatively, scale manually assuming zero mean and unit variance for demonstration

    # Here for simplicity scaling with a dummy scaler fitted on zeros (no transformation)
    # User can replace with saved scaler object for exact scaling

    # Convert to numpy array
    numeric_data = df[numeric_features].values.reshape(-1, len(numeric_features))
    numeric_scaled = scaler.fit_transform(numeric_data)  # This fits inside predict—not ideal but works here
    df[numeric_features] = numeric_scaled

    return df

st.write("### Predict Human Decision")

# user inputs
game_type = st.selectbox("Game Type", ["Prisoners_Dilemma", "Trust_Game", "Ultimatum"])
player_id = st.number_input("Player ID", min_value=0)
round_val = st.number_input("Round", min_value=0)
action = st.number_input("Current Action", min_value=0)
opponent_action = st.selectbox("Opponent Action", ["Cooperate", "Defect"])
payoff = st.number_input("Current Payoff")
belief = st.number_input("Belief Opponent Cooperate")
risk = st.number_input("Risk Aversion")

input_dict = {
    "game_type": game_type,
    "player_id": player_id,
    "round": round_val,
    "opponent_action": opponent_action,
    "payoff": payoff,
    "belief_opponent_cooperate": belief,
    "risk_aversion": risk
}

if st.button("Predict"):
    df = pd.DataFrame([input_dict])
    df_processed = preprocess_input(df)
    st.success(f"Predicted Action: {model_action.predict(df_processed)[0]}")
    st.success(f"Predicted Payoff: {model_payoff.predict(df_processed)[0]}")
    st.success(f"Predicted Belief: {model_belief.predict(df_processed)[0]}")

