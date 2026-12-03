#No imputer, Random Forest handles mising values itself

import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report

SCORING = "balanced_accuracy"   # or "accuracy" / "f1"

df = pd.read_csv("./data/water_potability.csv")

X, y = df.drop(columns = "Potability"), df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, stratify = y, random_state = 42
)

pipe = Pipeline(
    [
        ("rf", RandomForestClassifier(n_estimators = 100, random_state = 42))
    ]
)

param_grid = {
    "rf__max_depth": [None, 5, 10, 20],

    "rf__min_samples_leaf": [1, 2, 5, 10],

    "rf__max_features": ["sqrt", "log2"],
}

cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

grid = GridSearchCV(
    pipe,
    param_grid,
    cv = cv, 
    scoring = SCORING, 
    n_jobs = -1,
)

grid.fit(X_train, y_train)

print("Preprocessing: none (native missing-value handling), n_estimators = 100")

print(grid.best_params_)

print(f"CV score: {grid.best_score_:.3f}")

print(classification_report(y_test, grid.predict(X_test)))

report = classification_report(y_test, grid.predict(X_test), output_dict = True)

row = {
    "model": "RF_v4_no_imputer",

    "accuracy": report["accuracy"],

    "precision_potable": report["1"]["precision"],

    "recall_potable": report["1"]["recall"],

    "f1_potable": report["1"]["f1-score"],
}

pd.DataFrame([row]).to_csv("results/rf_v4_row.csv", index = False)