import sys
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model_file = sys.argv[1]
metrics_file = sys.argv[2]

saved_object = joblib.load(model_file)

model = saved_object["model"]
X_test = saved_object["X_test"]
y_test = saved_object["y_test"]

y_pred = model.predict(X_test)

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1_score": f1_score(y_test, y_pred)
}

metrics_df = pd.DataFrame([metrics])
metrics_df.to_csv(metrics_file, index=False)

print(metrics_df)
