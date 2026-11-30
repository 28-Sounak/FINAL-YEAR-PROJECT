#KNNImputer + StandardScaler

import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.impute import KNNImputer

from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import classification_report

SCORING = "balanced_accuracy" #or "accuracy"/"f1"

df = pd.read_csv("./data/water_potability.csv")

X, y = df.drop(columns = "Potability"), df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, stratify = y, random_state = 42)

pipe = Pipeline(
    [
        ("impute", KNNImputer(n_neighbors = 5)),

        ("scale", StandardScaler()),

        ("knn", KNeighborsClassifier()),
    ]
)

param_grid = {
    "knn__n_neighbors": list(range(3, 52, 2)),

    "knn__weights": ["uniform", "distance"],

    "knn__p": [1, 2],
}

cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42)

grid = GridSearchCV(pipe, param_grid, cv = cv, scoring = SCORING, n_jobs = 1)

grid.fit(X_train, y_train)

print("Preprocessing: KNN imputer + StandardScaler")

print(grid.best_params_)

print(f"CV score: {grid.best_score_:.3f}")

print(classification_report(y_test, grid.predict(X_test)))

report = classification_report(y_test, grid.predict(X_test), output_dict = True)

row = {
    "model": "KNN_v7_knnimp_standard",

    "accuracy": report["accuracy"],

    "precision_potable": report["1"]["precision"],

    "recall_potable": report["1"]["recall"],

    "f1_potable": report["1"]["f1-score"],
}

pd.DataFrame([row]).to_csv("results/knn_v7_row.csv", index = False)