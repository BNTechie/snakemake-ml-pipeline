import sys
import pandas as pd
from sklearn.preprocessing import StandardScaler

input_file = sys.argv[1]
output_file = sys.argv[2]
df = pd.read_csv(input_file)
X = df.drop(columns=["target"])
y = df["target"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
processed_df = pd.DataFrame(X_scaled, columns=X.columns)
processed_df["target"] = y.values
processed_df.to_csv(output_file, index=False)
print(f"Preprocessed data saved to {output_file}")
