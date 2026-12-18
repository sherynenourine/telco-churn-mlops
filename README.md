# Projet fil rouge MLOps - CODA M2

## Présentation du projet

L'objectif est de construire progressivement un pipeline MLOps
permettant de prédire la résiliation des clients à partir du
dataset Telco Customer Churn.

## Jour 1 - Versionnement et reproductibilité avec DVC

### Dataset

- Source : Telco Customer Churn (Kaggle)
- 7 043 clients et 21 colonnes
- Variable cible : Churn
- Entraînement : 5 634 observations
- Test : 1 409 observations

### Travail réalisé

- Initialisation du dépôt Git et de DVC.
- Configuration d'un remote local dans /tmp/dvc-storage.
- Versionnement du dataset et du premier modèle.
- Création du pipeline DVC : prepare, train et evaluate.
- Entraînement d'un Random Forest.
- Test de reproductibilité en passant de 200 à 400 arbres.

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Environnement utilisé : Python 3.13.2 et DVC 3.67.1.

### Reproduction du pipeline

Sur la machine d'origine :

```bash
dvc pull
dvc repro
dvc metrics show
```

Sur une autre machine, le remote local n'est pas accessible.
Il faut récupérer le dataset depuis Kaggle ou utiliser la copie
fournie par le professeur et la placer dans
data/raw/telco_churn.csv avant de lancer le pipeline.

Source : https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Résultats du jour 1

| Métrique | 200 arbres | 400 arbres |
|---|---:|---:|
| Accuracy | 0.8070 | 0.8048 |
| F1-score | 0.5841 | 0.5750 |
| ROC-AUC | 0.8415 | 0.8423 |

La modification du nombre d'arbres permet de montrer
la reproductibilité du pipeline avec DVC.

-
## Jour 2 - Suivi des expériences avec MLflow

L'objectif de cette deuxième journée était de tracer les
entraînements du modèle Random Forest et de gérer ses
différentes versions avec MLflow.

### Lancement du serveur MLflow

Le serveur utilise une base SQLite et un stockage local
des artefacts dans le dossier mlruns.

### Expériences réalisées

Trois entraînements ont été réalisés en faisant varier
le nombre d'arbres du Random Forest.

| Nombre d'arbres | Accuracy | F1-score | ROC-AUC |
|---|---|---|---|
| 400 | 0.8048 | 0.5750 | 0.8423 |
| 200 | 0.8070 | 0.5841 | 0.8415 |
| 600 | 0.8070 | 0.5841 | 0.8421 |

Chaque run contient les hyperparamètres, les métriques,
le commit Git, le hash DVC du dataset, la matrice de
confusion et la courbe ROC.

### Model Registry

Les trois modèles ont été enregistrés sous le nom
churn-model.

La version 2 (200 arbres) a été retenue comme champion
car ses performances sont proches du modèle à 600 arbres,
avec un nombre d'arbres moins important.

La version 3 conserve l'alias staging.

Un rollback vers la version 1 a également été simulé,
avant de restaurer la version 2.

### Limites actuelles

Le stockage DVC et le serveur MLflow sont locaux.
Le déploiement, le monitoring et les alertes seront
traités lors des prochaines journées.