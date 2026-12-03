#KNNImputer

import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.impute import KNNImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report

SCORING = "balanced_accuracy"

df = pd.read_csv("./data/water_potability.csv")

X, y = df.drop(columns = "Potability"), df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, stratify = y, random_state = 42
)

pipe = Pipeline(
    [
        ("impute", KNNImputer(n_neighbors = 5)),

        ("rf", RandomForestClassifier(n_estimators = 100, random_state = 42)),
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
    n_jobs = -1
)

grid.fit(X_train, y_train)

print("Preprocessing: KNN Imputer (no scaler), n_estimators = 100")

print(grid.best_params_)

print(f"CV score: {grid.best_score_:.3f}")

print(classification_report(y_test, grid.predict(X_test)))

report = classification_report(y_test, grid.predict(X_test), output_dict = True)

row = {
    "model": "RF_v3_knn",

    "accuracy": report["accuracy"],

    "precision_potable": report["1"]["precision"],

    "recall_potable": report["1"]["recall"],

    "f1_potable": report["1"]["f1-score"],
}

pd.DataFrame([row]).to_csv("results/random_forest_v3_row.csv", index = False)