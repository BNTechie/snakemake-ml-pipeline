import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

input_file = sys.argv[1]
model_file = sys.argv[2]
test_size = float(sys.argv[3])
random_state = int(sys.argv[4])

df = pd.read_csv(input_file)

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=random_state
)

model.fit(X_train, y_train)


joblib.dump(
    {
        "model": model,
        "X_test": X_test,
        "y_test": y_test
    },
    model_file
)
