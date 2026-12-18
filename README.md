# CODA M2 MLOps — Bank Marketing

## Présentation du projet

Avant un appel commercial, peut-on estimer la probabilité
qu'un client souscrive un dépôt à terme ?

L'objectif de ce projet est de construire progressivement
un pipeline MLOps reproductible, traçable, déployable
et monitoré dans un contexte bancaire.

La cible `y` vaut 1 pour `yes` et 0 pour `no`.

Source : [Bank Marketing, Moro, Rita et Cortez, UCI](https://doi.org/10.24432/C5K306).

Licence : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

On utilise les 45 211 lignes de `bank-full.csv`.

Les anciennes captures dans `docs/telco/` concernent
uniquement le projet initial Telco Customer Churn.

## Jour 1 — Versionnement et reproductibilité avec DVC

### Dataset

- 45 211 observations.
- 15 variables explicatives après suppression de `duration`.
- 5 289 souscriptions.
- 39 922 non-souscriptions.
- 36 168 observations d'entraînement.
- 9 043 observations de test.

Le dataset est déséquilibré : environ 11,7 % des clients
ont souscrit un dépôt à terme.

### Installation

Depuis la racine du dépôt, sous macOS ou Linux avec
Python 3.13, créer l'environnement si nécessaire.

```bash
git switch bank-marketing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Récupération des données

Le stockage DVC configuré dans `.dvc/config` est local
et temporaire (`/tmp/dvc-storage`).

Sur la machine qui possède déjà les données :

```bash
dvc pull data/raw/bank-full.csv.dvc
```

Sur une autre machine, télécharger la même version
du dataset depuis UCI.

```bash
curl -fL 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip' -o /tmp/bank-marketing.zip
unzip -p /tmp/bank-marketing.zip bank.zip > /tmp/bank.zip
unzip -p /tmp/bank.zip bank-full.csv > data/raw/bank-full.csv
dvc status data/raw/bank-full.csv.dvc
```

Vérifier que DVC ne signale aucun changement du CSV
avant de poursuivre.

Le dataset a été versionné avec :

```bash
dvc add data/raw/bank-full.csv
dvc push data/raw/bank-full.csv.dvc
```

Git conserve le fichier de métadonnées et DVC gère
le contenu du dataset.

### Pipeline DVC

Le pipeline contient trois étapes :

prepare → train → evaluate.

**Préparation**

Le script `src/prepare.py` lit le CSV avec le séparateur
`;` et supprime la variable `duration`, car la durée
de l'appel n'est pas connue avant celui-ci.

Cette suppression permet d'éviter une fuite de données
(data leakage).

On conserve la catégorie `unknown` et le code
`pdays = -1` pour les clients sans contact lors d'une
campagne précédente.

**Entraînement**

La séparation stratifiée conserve la proportion
des souscriptions dans les jeux d'entraînement et de test.

Le script `src/train.py` encode les variables catégorielles
avec OneHotEncoder et entraîne un RandomForestClassifier.

Le modèle est enregistré dans `models/model.pkl`.

**Évaluation**

Le script `src/evaluate.py` produit :

- `metrics.json`
- `reports/confusion_matrix.png`

Les métriques utilisées sont l'accuracy, le F1-score
et la ROC-AUC.

### Reproduction du pipeline

```bash
dvc repro
dvc metrics show
dvc status
```

Pour démontrer la reproductibilité, le nombre d'arbres
du Random Forest a été modifié dans `params.yaml`.

DVC réexécute les étapes concernées par cette modification,
sans relancer inutilement la préparation des données.

## Jour 2 — Suivi des expériences avec MLflow

### Lancement de MLflow

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
python src/train_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

L'interface MLflow est accessible à l'adresse :

http://127.0.0.1:5000

L'expérience utilisée est `bank-marketing-classification`.

Le script enregistre pour chaque entraînement :

- Les hyperparamètres.
- Le commit Git.
- Le hash DVC du dataset.
- Les métriques de performance.
- La matrice de confusion.
- La courbe ROC.
- Le modèle entraîné.

### Comparaison des expériences

Trois entraînements ont été réalisés en faisant varier
le nombre d'arbres, tout en conservant une profondeur
maximale de 8 et un random_state de 42.

| Nombre d'arbres | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|
| 600 | 0.8944 | 0.2648 | 0.7923 |
| 200 | 0.8942 | 0.2633 | 0.7923 |
| 400 | 0.8943 | 0.2635 | 0.7924 |

Les performances des trois modèles sont très proches.
Augmenter le nombre d'arbres n'améliore donc pas
significativement les résultats sur ce jeu de test.

### Interprétation des résultats

Le modèle à 600 arbres obtient une accuracy de 89,44 %.
Cependant, prédire systématiquement une non-souscription
donnerait déjà environ 88,30 % d'accuracy.

Le déséquilibre des classes explique pourquoi cette
métrique ne suffit pas à évaluer le modèle.

Le F1-score reste faible. Le modèle détecte seulement
172 des 1 058 souscriptions réelles du jeu de test.

Le rappel de la classe positive est donc d'environ 16,3 %.

Une piste d'amélioration serait de mieux prendre en compte
le déséquilibre des classes lors de l'entraînement.

### Model Registry

Les trois modèles ont été enregistrés dans le registre
`bank-marketing-model`.

| Version | Nombre d'arbres | Alias |
|---|---|---|
| v1 | 600 | champion |
| v2 | 200 | Aucun |
| v3 | 400 | staging |

La version 1 a été retenue comme champion pour son
F1-score légèrement supérieur.

Ce choix reste expérimental, car les différences entre
les modèles sont faibles et la comparaison a été réalisée
sur le même jeu de test.

Chaque nouvel entraînement crée une version et déplace
l'alias staging vers celle-ci.

L'alias champion est attribué manuellement dans
le Model Registry après comparaison des résultats.

La configuration actuelle du pipeline DVC utilise
400 arbres, tandis que le champion MLflow utilise
600 arbres.

### Captures d'écran

Les captures des expériences bancaires et du registre
des modèles sont disponibles dans `docs/bank-marketing/`.

## Limites et prochaines étapes

Le stockage distant DVC et les expériences MLflow
sont actuellement hébergés en local.

Les prochaines journées seront consacrées à la détection
de dérive des données, au déploiement du modèle,
à l'orchestration, au monitoring et aux alertes.