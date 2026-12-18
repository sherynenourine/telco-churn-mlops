"""Prépare le dataset Bank Marketing.

Entrée : data/raw/bank-full.csv
Sorties : data/processed/train.csv, data/processed/test.csv
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bank-full.csv"
OUT = ROOT / "data" / "processed"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["prepare"]


def main() -> None:
    params = load_params()
    df = pd.read_csv(RAW, sep=";")

    # La durée de l'appel est inconnue au moment de la prédiction.
    df = df.drop(columns=["duration"])
    df["y"] = df["y"].map({"no": 0, "yes": 1})

    train, test = train_test_split(
        df,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["y"],
    )

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print(f"train : {len(train)} lignes, test : {len(test)} lignes")


if __name__ == "__main__":
    main()
