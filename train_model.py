from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import joblib

def train(df):
    # 3 targets
    y_action = df["action"]
    y_payoff = df["payoff"]
    y_belief = df["belief_opponent_cooperate"]

    X = df.drop(["action", "payoff", "belief_opponent_cooperate"], axis=1)

    X_train, X_test, y1_train, y1_test = train_test_split(X, y_action, test_size=0.2)
    _, _, y2_train, y2_test = train_test_split(X, y_payoff, test_size=0.2)
    _, _, y3_train, y3_test = train_test_split(X, y_belief, test_size=0.2)

    # TRAIN MODELS
    model_action = RandomForestClassifier()
    model_payoff = RandomForestRegressor()
    model_belief = RandomForestRegressor()

    model_action.fit(X_train, y1_train)
    model_payoff.fit(X_train, y2_train)
    model_belief.fit(X_train, y3_train)

    joblib.dump(model_action, "model/model_action.pkl")
    joblib.dump(model_payoff, "model/model_payoff.pkl")
    joblib.dump(model_belief, "model/model_belief.pkl")

    return X_test, y1_test, y2_test, y3_test
