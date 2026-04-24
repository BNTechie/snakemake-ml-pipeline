import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=1000,
    n_features=8,
    n_informative=5,
    n_redundant=2,
    random_state=42
)
df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(1, 9)])
df["target"] = y
df.to_csv("data/raw/input_data.csv", index=False)
print("Synthetic dataset created successfully.")
