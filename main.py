from data_loader import load_data
from clean import clean
from preprocess import preprocess
from train_model import train
from evaluate import evaluate
import joblib

# 1. LOAD
df = load_data(r"c:/Users/ASUS/AppData/Local/Microsoft/Windows/INetCache/IE/DDJ04LFX/human_strategic_decision_dataset[1].csv")

# 2. CLEAN
df = clean(df)

# 3. PREPROCESS
df = preprocess(df)

# 4. TRAIN
X_test, y1_test, y2_test, y3_test = train(df)

# load trained models
model_action = joblib.load("model/model_action.pkl")
model_payoff = joblib.load("model/model_payoff.pkl")
model_belief = joblib.load("model/model_belief.pkl")

# 5. EVALUATE
acc, mse1, mse2 = evaluate(
    model_action, model_payoff, model_belief,
    X_test, y1_test, y2_test, y3_test
)

print("Accuracy (Action):", acc)
print("MSE (Payoff):", mse1)
print("MSE (Belief):", mse2)
