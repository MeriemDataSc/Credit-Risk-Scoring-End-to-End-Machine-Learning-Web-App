# Credit Risk Scoring – Application web de prédiction du risque de crédit

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)

## Description

Projet de data science **de bout en bout** : de l'exploration des données jusqu'au déploiement d'un modèle de machine learning dans une application web.

L'application aide à décider de l'octroi d'un prêt. À partir de quelques informations sur le demandeur, elle prédit si le dossier présente un **risque de défaut faible** (crédit accordé) ou **élevé** (crédit refusé).

Le modèle est une **régression logistique** entraînée avec scikit-learn, puis servie par une application **Flask** avec une interface HTML/CSS.

## Objectifs

- Explorer et préparer un jeu de données réel de demandes de prêt (valeurs manquantes, encodage des variables).
- Comparer plusieurs algorithmes de classification et choisir le plus performant.
- Réduire le modèle aux variables les plus utiles, pour une application simple à utiliser.
- Déployer le modèle dans une application web qui renvoie une décision de crédit en temps réel.

## Aperçu de l'application

![Application Credit Risk Assessment](images/app_screenshot.jpg)

L'utilisateur renseigne trois informations :

| Champ | Variable | Valeurs |
|---|---|---|
| Historique de crédit | `Credit_History` | 1 = remboursements passés conformes, 0 = incident |
| Situation matrimoniale | `Married` | 1 = marié(e), 0 = autre |
| Revenu mensuel du co-emprunteur | `CoapplicantIncome` | montant numérique |

L'application affiche alors la décision : **APPROVED – Low Default Risk** ou **REJECTED – High Credit Repayment Risk**.

## Architecture du projet

```mermaid
flowchart LR
    A[Données de prêts<br/>614 demandes] --> B[Préparation<br/>valeurs manquantes, encodage]
    B --> C[Analyse exploratoire]
    C --> D[Modélisation<br/>Logit, KNN, Arbre de décision]
    D --> E[Sélection de variables<br/>3 variables retenues]
    E --> F[Modèle final<br/>model.pkl]
    F --> G[Application Flask<br/>app.py + templates]
    G --> H[Décision de crédit<br/>dans le navigateur]
```

## Démarche

### 1. Données

Le projet utilise le jeu de données public **Loan Prediction** (Analytics Vidhya, disponible sur Kaggle) : 614 demandes de prêt et 13 variables.

- **Variables explicatives :** sexe, situation matrimoniale, personnes à charge, niveau d'études, statut d'indépendant, revenus du demandeur et du co-emprunteur, montant et durée du prêt, historique de crédit, zone du bien.
- **Variable cible :** `Loan_Status` (Y = prêt accordé, N = prêt refusé), recodée en 1 / 0.

### 2. Préparation des données

- Séparation des variables qualitatives et quantitatives.
- Valeurs manquantes :
  - variables qualitatives : remplacement par la modalité la plus fréquente ;
  - variables quantitatives : remplissage par la valeur suivante (*backward fill*).
- Encodage des variables qualitatives avec `LabelEncoder`.
- Suppression de l'identifiant `Loan_ID`.

### 3. Analyse exploratoire

- Répartition de la cible : 422 prêts accordés et 192 refusés. Les classes sont déséquilibrées.
- Croisement de la décision avec l'historique de crédit, le sexe, la situation matrimoniale, le niveau d'études et le statut d'indépendant.
- Relation entre les revenus (demandeur, co-emprunteur) et la décision.

L'**historique de crédit** ressort nettement comme le facteur le plus discriminant.

### 4. Modélisation

- Découpage apprentissage / test (80 % / 20 %), **stratifié** sur la cible pour conserver la proportion de prêts accordés.
- Trois modèles comparés : **régression logistique**, **k plus proches voisins (KNN)**, **arbre de décision**.
- Métrique : **accuracy** sur l'échantillon de test.

### 5. Sélection de variables

Le modèle a été réentraîné sur trois variables seulement : `Credit_History`, `Married`, `CoapplicantIncome`. La régression logistique garde la même performance qu'avec les 11 variables, et le formulaire de l'application devient beaucoup plus simple.

### 6. Déploiement

- Le modèle final est sauvegardé avec `pickle` (`model.pkl`).
- `app.py` charge le modèle, reçoit les données du formulaire (route `/predict`) et renvoie la décision à la page HTML.
- L'interface est construite avec un template Jinja2 (`templates/index.html`) et une feuille de style (`static/style.css`).

## Résultats

Accuracy sur l'échantillon de test (123 demandes) :

| Modèle | 11 variables | 3 variables |
|---|---|---|
| **Régression logistique** | **85,4 %** | **85,4 %** |
| Arbre de décision | 67,5 % | 70,7 % |
| KNN | 65,0 % | 69,9 % |

Pour comparaison, un modèle qui accorderait tous les prêts aurait une accuracy d'environ 69 % (part de la classe majoritaire).

- La **régression logistique** est le modèle le plus performant : c'est elle qui est déployée.
- Réduire le modèle à 3 variables **ne dégrade pas** sa performance.
- Dans le modèle final, l'**historique de crédit** a de loin le poids le plus fort : un incident de remboursement fait fortement baisser la probabilité d'accord.

## Limites et pistes d'amélioration

- **Évaluation :** l'accuracy seule ne suffit pas avec des classes déséquilibrées. Il faudrait ajouter la matrice de confusion, la précision, le rappel, le F1-score et l'AUC, et utiliser une validation croisée.
- **Préparation :** l'imputation par *backward fill* dépend de l'ordre des lignes ; une imputation par la médiane ou par modèle serait plus robuste. Un `Pipeline` scikit-learn (imputation, standardisation, modèle) rendrait le traitement reproductible de bout en bout.
- **Modèles :** tester d'autres algorithmes (forêt aléatoire, gradient boosting) et optimiser les hyperparamètres.
- **Équité :** la situation matrimoniale est une caractéristique personnelle. Son usage dans une décision de crédit réelle pose une question de non-discrimination ; une version métier devrait la remplacer par des variables financières (revenus, montant et durée du prêt, taux d'endettement).
- **Application :** ajouter la probabilité de défaut à côté de la décision, valider les saisies et déployer l'application en ligne (Render, Heroku…).

## Outils

| Outil | Usage |
|---|---|
| **Python** | Langage principal |
| **pandas, NumPy** | Préparation des données |
| **Matplotlib, seaborn** | Analyse exploratoire et visualisation |
| **scikit-learn** | Encodage, découpage, modélisation, évaluation |
| **pickle** | Sauvegarde du modèle |
| **Flask, Jinja2** | Application web et rendu des pages |
| **HTML, CSS** | Interface utilisateur |
| **Jupyter Notebook** | Analyse et modélisation |

## Structure du dépôt

```
Credit-risk-app/
├── README.md
├── requirements.txt         # dépendances Python
├── .gitignore
├── model_credit.ipynb       # préparation, exploration, modélisation
├── model.pkl                # modèle final (régression logistique)
├── app.py                   # application Flask
├── templates/
│   └── index.html           # page web (formulaire + résultat)
├── static/
│   ├── style.css            # mise en forme
│   └── *.jpg / *.jpeg       # images de l'interface
└── images/
    └── app_screenshot.jpg   # capture de l'application
```

## Utilisation

1. Cloner le dépôt et installer les dépendances :

```bash
git clone https://github.com/MeriemDataSc/Credit-risk-app.git
cd Credit-risk-app
pip install -r requirements.txt
```

2. Lancer l'application :

```bash
python app.py
```

3. Ouvrir http://127.0.0.1:5000 dans un navigateur, remplir le formulaire et cliquer sur **EVALUATE RISK**.

Pour réentraîner le modèle, télécharger le fichier `train_u6lujuX_CVtuZ9i` du jeu de données Loan Prediction, le placer à la racine du dépôt et exécuter `model_credit.ipynb`. Le fichier de données n'est pas inclus dans le dépôt.

## Auteure

**Meriem Arour** – Master II Économétrie et Data Science, Aix-Marseille Université

[LinkedIn](https://www.linkedin.com/in/meriem-arour) · [GitHub](https://github.com/MeriemDataSc)

