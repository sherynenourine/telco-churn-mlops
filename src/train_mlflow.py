"""
Entraîne le modèle Bank Marketing et trace l'expérience dans MLflow.
"""

import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

TRAIN = ROOT / "data" / "processed" / "train.csv"
TEST = ROOT / "data" / "processed" / "test.csv"
DVC_FILE = ROOT / "data" / "raw" / "bank-full.csv.dvc"
REPORTS = ROOT / "reports"

EXPERIMENT = "bank-marketing-classification"
REGISTERED_MODEL = "bank-marketing-model"
ALIAS = "staging"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def dvc_data_hash() -> str:
    with open(DVC_FILE, encoding="utf-8") as f:
        meta = yaml.safe_load(f)
        print("DVC :", meta)

    return meta["outs"][0]["md5"]


def build_model(params: dict, X: pd.DataFrame) -> Pipeline:

    numeric = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    return Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [
                        ("num", "passthrough", numeric),
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore"),
                            categorical,
                        ),
                    ]
                ),
            ),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    random_state=params["random_state"],
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main() -> None:

    # Chargement des paramètres et des données
    params = load_params()

    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)

    X_train = train.drop(columns=["y"])
    y_train = train["y"]

    X_test = test.drop(columns=["y"])
    y_test = test["y"]

    # Entraînement du modèle
    model = build_model(params, X_train)
    model.fit(X_train, y_train)

    # Prédictions et évaluation
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }

    # Génération des graphiques
    REPORTS.mkdir(parents=True, exist_ok=True)

    ConfusionMatrixDisplay.from_predictions(y_test, pred)

    plt.savefig(
        REPORTS / "confusion_matrix.png",
        dpi=120,
        bbox_inches="tight",
    )

    plt.close()

    RocCurveDisplay.from_predictions(y_test, proba)

    plt.savefig(
        REPORTS / "roc_curve.png",
        dpi=120,
        bbox_inches="tight",
    )

    plt.close()

    # Connexion au serveur MLflow
    mlflow.set_tracking_uri(
        os.environ.get(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000",
        )
    )

    mlflow.set_experiment(EXPERIMENT)

    run_name = (
        f"rf-n{params['n_estimators']}"
        f"-d{params['max_depth']}"
    )

    # Création du run MLflow
    with mlflow.start_run(run_name=run_name):

        mlflow.log_params(
            {
                "n_estimators": params["n_estimators"],
                "max_depth": params["max_depth"],
                "random_state": params["random_state"],
                "git_commit": git_commit(),
                "dvc_data_hash": dvc_data_hash(),
            }
        )

        mlflow.set_tags(
            {
                "dataset": "bank-marketing",
                "env": "dev",
            }
        )

        mlflow.log_metrics(metrics)

        mlflow.log_artifact(
            str(REPORTS / "confusion_matrix.png"),
            "plots",
        )

        mlflow.log_artifact(
            str(REPORTS / "roc_curve.png"),
            "plots",
        )

        # Enregistrement du modèle dans le registre
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.iloc[:5],
            registered_model_name=REGISTERED_MODEL,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    # Attribution de l'alias staging
    client = MlflowClient()

    client.set_registered_model_alias(
        REGISTERED_MODEL,
        ALIAS,
        str(info.registered_model_version),
    )

    # Affichage des résultats
    print(f"Run : {run_name}")
    print(f"Métriques : {metrics}")
    print(
        f"Modèle : {REGISTERED_MODEL} "
        f"v{info.registered_model_version} @{ALIAS}"
    )


if __name__ == "__main__":
    main()
