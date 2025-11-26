from sklearn.metrics import accuracy_score, mean_squared_error

def evaluate(model_action, model_payoff, model_belief, X_test, y1_test, y2_test, y3_test):

    acc = accuracy_score(y1_test, model_action.predict(X_test))
    mse_payoff = mean_squared_error(y2_test, model_payoff.predict(X_test))
    mse_belief = mean_squared_error(y3_test, model_belief.predict(X_test))

    return acc, mse_payoff, mse_belief
