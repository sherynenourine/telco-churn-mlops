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