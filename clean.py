def clean(df):
    df = df.drop_duplicates()
    df = df.fillna(df.mean(numeric_only=True))
    return df
