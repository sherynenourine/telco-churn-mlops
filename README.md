# CODA M2 MLOps — Bank Marketing

Avant un appel commercial, peut-on estimer la probabilité qu'un client souscrive un dépôt à terme ? La cible `y` vaut 1 pour `yes` et 0 pour `no`.

Source — [Bank Marketing, Moro, Rita et Cortez, UCI](https://doi.org/10.24432/C5K306), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). On utilise les 45 211 lignes de `bank-full.csv`. Les anciennes captures dans `docs/telco/` concernent uniquement Telco.

## Jour 1 — Reproduire le pipeline DVC

Depuis la racine du dépôt, sous macOS ou Linux avec Python 3.13 et Bash ou Zsh, créer l'environnement si nécessaire.

```bash
git switch bank-marketing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Le stockage DVC configuré dans `.dvc/config` est local et temporaire (`/tmp/dvc-storage`). Sur la machine qui possède déjà la copie, utiliser `dvc pull data/raw/bank-full.csv.dvc`. Sur une autre machine, télécharger la même version depuis UCI.

```bash
curl -fL 'https://archive.ics.uci.edu/static/public/222/bank+marketing.zip' -o /tmp/bank-marketing.zip
unzip -p /tmp/bank-marketing.zip bank.zip > /tmp/bank.zip
unzip -p /tmp/bank.zip bank-full.csv > data/raw/bank-full.csv
dvc status data/raw/bank-full.csv.dvc
```

Vérifier que DVC ne signale aucun changement du CSV avant de poursuivre. Le pointeur a été créé avec `dvc add data/raw/bank-full.csv`. Git conserve ce pointeur et DVC conserve les données. Pour sauvegarder le CSV dans le stockage local après mise en cache, utiliser `dvc push data/raw/bank-full.csv.dvc`.

```bash
dvc repro
dvc metrics show
dvc status
```

1. **Préparation.** `src/prepare.py` lit le séparateur `;` et retire `duration` car la durée ne sera connue qu'après l'appel. On suppose que le jour, le mois, le canal et le rang de l'appel sont connus lors de sa planification. On garde la catégorie `unknown` et le code `pdays = -1` pour les clients sans contact lors d'une campagne précédente.
2. **Entraînement.** La séparation stratifiée conserve environ 11,7 % de souscriptions dans chaque jeu (36 168 lignes d'entraînement et 9 043 de test). Dans `src/train.py`, le pipeline apprend les catégories sur le train avec `OneHotEncoder` et conserve les colonnes numériques. Le `RandomForestClassifier` utilise 600 arbres, une profondeur maximale de 8 et une graine de 42 selon `params.yaml`. Le modèle est écrit dans `models/model.pkl`.
3. **Évaluation.** `src/evaluate.py` produit `metrics.json` et `reports/confusion_matrix.png`. L'accuracy mesure la proportion de réponses correctes. Le F1 combine précision et rappel pour les souscriptions. La ROC-AUC évalue le classement des clients à partir des probabilités.

Avec ces paramètres, le test donne une accuracy de 0,8944, un F1 de 0,2648 et une ROC-AUC de 0,7923. Prédire toujours « non » donnerait déjà 88,30 % de réponses correctes. Le F1 faible invite donc à examiner les souscriptions manquées dans la matrice de confusion.

## Jour 2 — Suivre un entraînement avec MLflow

Exécuter depuis la racine après DVC. La base SQLite locale contient les expériences et le registre.

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
python src/train_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Dans [MLflow](http://127.0.0.1:5000), ouvrir `bank-marketing-classification`. Le script réentraîne le modèle, consigne les paramètres, le commit Git, le hash DVC et les trois métriques. Les artefacts du run incluent la matrice de confusion et la courbe ROC. Sans la variable d'environnement, le script attend un serveur MLflow sur le port 5000.

Chaque exécution crée une version de `bank-marketing-model` et lui attribue `staging`. Pour comparer des candidats, modifier `train.n_estimators` dans `params.yaml`, relancer `dvc repro`, enregistrer les changements dans Git puis relancer le script MLflow. Garder la même séparation pour la comparaison.

Dans **Models**, ouvrir la version retenue après comparaison et lui attribuer manuellement l'alias `champion` dans **Aliases**. Justifier le choix par le F1, la ROC-AUC et les erreurs observées. Un nouvel entraînement déplace seulement `staging`.
