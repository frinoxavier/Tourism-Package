
import pandas as pd
import numpy as np
import joblib
import json
import mlflow
import mlflow.sklearn

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

#path definition

BASE_DIR = Path(__file__).resolve().parent

TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"

MODEL_PATH = BASE_DIR / "best_model.joblib"
CV_RESULTS_PATH = BASE_DIR / "cv_results.csv"
PARAMS_PATH = BASE_DIR / "best_params.json"

# load train and test data
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

TARGET = "ProdTaken"

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# identify numerical and categorical values

numerical_columns = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical columns:", numerical_columns)
print("\nCategorical columns:", categorical_columns)

# data pre-processing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Choosing random forest model

rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced"
)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", rf)
])

# define hyperparameter

param_grid = {
    "classifier__n_estimators": [150, 300],
    "classifier__max_depth": [None, 15],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2]
}

# hyperparameter tuning

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

# mlflow checking

mlflow.set_experiment("Tourism_Package_Prediction")

with mlflow.start_run(run_name="RandomForest_Tuning"):

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Log best parameters
    mlflow.log_param(
        "model_type",
        "RandomForestClassifier"
    )

    mlflow.log_params(grid_search.best_params_)

    mlflow.log_param("cv_folds", 5)
    mlflow.log_param("scoring", "f1")

    # Save all tuning results
    cv_results = pd.DataFrame(grid_search.cv_results_)
    cv_results.to_csv(CV_RESULTS_PATH, index=False)

    mlflow.log_artifact(str(CV_RESULTS_PATH))

    # Save best parameters
    with open(PARAMS_PATH, "w") as f:
        json.dump(grid_search.best_params_, f, indent=4)

    mlflow.log_artifact(str(PARAMS_PATH))

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross Validation F1:")
    print(grid_search.best_score_)

    # model evaluation

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_prob)

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc
    }

    mlflow.log_metrics(metrics)

    print("\nModel Evaluation:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    #saving the model

    joblib.dump(best_model, MODEL_PATH)

    mlflow.log_artifact(str(MODEL_PATH))

    # Generate MLflow model signature
    input_example = X_train.head(5)

    signature = mlflow.models.infer_signature(
        input_example,
        best_model.predict(input_example)
    )

    # Log model to MLflow
    mlflow.sklearn.log_model(
    sk_model=best_model,
    name="random_forest_model",
    signature=signature,
    input_example=input_example,

    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.compose._column_transformer._RemainderColsList",
        "sklearn.tree._tree.Tree"
    ]
)

    print("\nBest model saved:", MODEL_PATH)

print("\nMODEL BUILDING AND EXPERIMENT TRACKING COMPLETED!")

