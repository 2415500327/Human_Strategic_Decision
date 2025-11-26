def preprocess(df):
    # dataset has categorical columns, encode them before normalization
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    import pandas as pd

    # Separate target columns to keep them safe
    target_cols = ["action", "payoff", "belief_opponent_cooperate"]
    
    # Split features and target separately
    df_features = df.drop(columns=target_cols)
    df_target = df[target_cols]

    # Separate categorical and numeric columns among features
    categorical_cols = df_features.select_dtypes(include=['object']).columns.tolist()
    numeric_cols = df_features.select_dtypes(include=['number']).columns.tolist()

    # One hot encode categorical columns
    if categorical_cols:
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded = encoder.fit_transform(df_features[categorical_cols])
        encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols), index=df_features.index)
        df_features = pd.concat([df_features.drop(columns=categorical_cols), encoded_df], axis=1)

    # Normalize numeric columns
    scaler = StandardScaler()
    df_features[numeric_cols] = scaler.fit_transform(df_features[numeric_cols])

    # Recombine features and target columns to return
    df_processed = pd.concat([df_features, df_target], axis=1)

    return df_processed
