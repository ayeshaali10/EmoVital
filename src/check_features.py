import pandas as pd

df = pd.read_csv("data/processed/wesad_features_60s.csv")
print(df.groupby("subject")[["hr_mean", "hrv_rmssd", "eda_mean", "temp_mean"]].mean().round(1))
