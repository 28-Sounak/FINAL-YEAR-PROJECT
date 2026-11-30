import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

from sklearn.feature_selection import SequentialFeatureSelector

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import classification_report

SCORING = "balanced_accuracy"   # or "accuracy" / "f1"

df = pd.read_csv("./data/water_potability.csv")

X, y = df.drop(columns="Potability"), df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe = Pipeline(
    [
    ("impute", SimpleImputer(strategy="median")),

    ("scale", StandardScaler()),

    ("select", SequentialFeatureSelector(

        KNeighborsClassifier(n_neighbors=15),

        direction="forward", scoring=SCORING, cv=3)),

    ("knn", KNeighborsClassifier()),
]
)

param_grid = {
    "select__n_features_to_select": [4, 6, 8],

    "knn__n_neighbors": [5, 9, 15, 21, 31, 41],

    "knn__weights": ["uniform", "distance"],

    "knn__p": [1, 2],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(pipe, param_grid, cv=cv, scoring=SCORING, n_jobs=-1)

grid.fit(X_train, y_train)

mask = grid.best_estimator_.named_steps["select"].get_support()

selected = list(X.columns[mask])

print("Preprocessing: median imputer + StandardScaler + SequentialFeatureSelector (forward, KNN)")

print(grid.best_params_)

print(f"Selected features ({len(selected)}): {selected}")

print(f"CV score: {grid.best_score_:.3f}")

print(classification_report(y_test, grid.predict(X_test)))

report = classification_report(y_test, grid.predict(X_test), output_dict=True)

row = {
    "model": "KNN_v9_sfs_forward",

    "accuracy": report["accuracy"],

    "precision_potable": report["1"]["precision"],

    "recall_potable": report["1"]["recall"],

    "f1_potable": report["1"]["f1-score"],
}

pd.DataFrame([row]).to_csv("results/knn_v9_row.csv", index=False)