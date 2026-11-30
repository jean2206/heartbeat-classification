# Plan de travail – ECG Heartbeat Classification

Période : du 30 novembre au 15 décembre 2026\
Dataset : MIT-BIH\
Livrables : rapport PDF, dépôt GitHub et support de soutenance.

Le planning est construit autour des quatre réunions avec ton superviseur. Chaque réunion doit correspondre à un jalon technique, avec des résultats concrets à présenter.

L'objectif est de terminer les expérimentations le 11 décembre au soir, afin de consacrer les deux derniers jours à la consolidation du rapport et à la préparation de la soutenance.

## 1. Planning général

Data / ML

Deep Learning

Transfer Learning

Documentation

Réunions

| Jalon | Date         | Résultat attendu                        |
| ----- | ------------ | --------------------------------------- |
| J1    | 02/12 – 13h  | EDA et protocole expérimental           |
| J2    | 05/12 – 9h30 | Résultats Machine Learning              |
| J3    | 09/12 – 13h  | Résultats CNN 1D                        |
| J4    | 12/12 – 9h30 | Transfer Learning et comparaison finale |
| J5    | 14/12 – 13h  | Soutenance blanche                      |
| J6    | 15/12        | Soutenance finale                       |

## 2. Plan de travail journalier

Avancement global du projet

# 0 %

0 / 106 tâches réalisées

Tout déplier

Lundi 30 novembreInitialisation du projet0/6

Créer le dépôt GitHub et le README.md.

Créer l'arborescence du projet.

Configurer l'environnement Python et les dépendances.

Télécharger les fichiers MIT-BIH.

Créer le notebook 01_EDA.ipynb.

Charger les données et vérifier leurs dimensions.

Livrable de fin de journée

Dépôt GitHub opérationnel et données accessibles.

Mardi 1er décembreExploratory Data Analysis0/7

Analyser les valeurs manquantes et les doublons.

Analyser la distribution des classes.

Visualiser plusieurs signaux ECG par classe.

Calculer les signaux moyens et leur dispersion.

Analyser la longueur effective des signaux et le zero-padding.

Étudier les distributions statistiques des signaux.

Rédiger les premières observations dans le rapport.

Livrable de fin de journée

EDA complète et premières conclusions.

Mercredi 2 décembrePreprocessing et réduction de dimension0/7

Réunion superviseur — 13h00

Définir le protocole train / validation / test.

Vérifier la présence de doublons entre les ensembles.

Définir les métriques communes aux différents modèles.

Réaliser une PCA et analyser la variance expliquée.

Réaliser une projection UMAP sur un échantillon.

Présenter l'EDA et le protocole au superviseur.

Intégrer ses remarques.

Livrable de fin de journée

Protocole expérimental défini et données préparées.

Jeudi 3 décembreMachine Learning – Baselines0/8

Vendredi 4 décembreMachine Learning – Optimisation0/8

Samedi 5 décembreTransition vers le Deep Learning0/7

Réunion superviseur — 9h30

Dimanche 6 décembreCNN 1D – Premier entraînement0/6

Lundi 7 décembreCNN 1D – Optimisation0/6

Mardi 8 décembreCNN 1D – Évaluation et préparation du Transfer Learning0/7

Mercredi 9 décembreTransfer Learning – Faisabilité0/7

Réunion superviseur — 13h00

Jeudi 10 décembreTransfer Learning – Entraînement0/7

Vendredi 11 décembreÉvaluation finale et interprétabilité0/8

Samedi 12 décembreConsolidation du rapport0/7

Réunion superviseur — 9h30

Dimanche 13 décembreFinalisation des livrables0/7

Lundi 14 décembreSoutenance blanche0/5

Soutenance blanche — 13h00

Mardi 15 décembreSoutenance finale0/3

&#x20;Copier le planning au format Markdown

## 3. Structure du projet simplifiée

Compte tenu des recommandations du superviseur, inutile de consacrer du temps à une architecture logicielle complexe.

```
ECG-Heartbeat/
│
├── datasets/
├── models/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Machine_Learning.ipynb
│   ├── 03_CNN_1D.ipynb
│   ├── 04_Transfer_Learning.ipynb
│   └── 05_Evaluation.ipynb
├── scripts/
├── visualizations/
├── results/
├── reports/
├── README.md
├── requirements.txt
├── .gitattributes
└── .gitignore
```

## 4. Priorisation des activités

En cas de retard, certaines activités doivent être immédiatement abandonnées pour préserver le cœur du projet.

| Activité                                     | Priorité               |
| -------------------------------------------- | ---------------------- |
| EDA                                          | Indispensable          |
| Protocole expérimental                       | Indispensable          |
| Machine Learning classique                   | Indispensable          |
| CNN 1D                                       | Indispensable          |
| Gestion du déséquilibre                      | Indispensable          |
| Étude du Transfer Learning                   | Indispensable          |
| Comparaison des modèles                      | Indispensable          |
| Rapport PDF                                  | Indispensable          |
| GitHub                                       | Indispensable          |
| PCA / UMAP                                   | Haute                  |
| Feature engineering                          | Haute                  |
| Interprétabilité SHAP / Captum               | Haute                  |
| Optimisation approfondie des hyperparamètres | Moyenne                |
| Détection d'anomalies non supervisée         | Faible                 |
| Autoencodeurs / VAE                          | Faible                 |
| Streamlit                                    | Faible                 |
| Dataset PTB                                  | Hors périmètre initial |
| Spectrogrammes / CNN 2D                      | Hors périmètre initial |
| Apprentissage semi-supervisé                 | Hors périmètre initial |
| Docker / Industrialisation                   | Abandonné              |

## 5. Règles de travail quotidiennes

Pour éviter de perdre du temps durant ces deux semaines, je te recommande de systématiser les activités suivantes en fin de journée.

Checklist quotidienne

0/6

Sauvegarder les notebooks et les modèles entraînés.

Enregistrer les hyperparamètres et les résultats des expérimentations.

Exporter les graphiques pertinents pour le rapport.

Rédiger les observations et conclusions scientifiques de la journée.

Effectuer un commit et un push sur GitHub.

Vérifier l'atteinte du livrable quotidien.

&#x20;Réinitialiser

## 6. Gestion des risques et règles d'arbitrage

| Difficulté                              | Décision                                                                        |
| --------------------------------------- | ------------------------------------------------------------------------------- |
| EDA trop longue                         | Limiter les analyses à celles utiles à la modélisation                          |
| Entraînements ML trop longs             | Limiter le nombre de modèles et de configurations                               |
| UMAP trop coûteux                       | Travailler sur un sous-échantillon                                              |
| Optimisation CNN trop longue            | Conserver la meilleure architecture disponible                                  |
| ECGFounder incompatible                 | Documenter l'incompatibilité et privilégier une étude de faisabilité rigoureuse |
| Manque de temps pour l'interprétabilité | Analyser quelques prédictions représentatives                                   |
| Retard sur le rapport                   | Supprimer les expérimentations secondaires                                      |
| Décalage de la soutenance               | Considérer les jours supplémentaires comme du temps de consolidation            |

## 7. Principes directeurs

Je retiendrais quatre règles fondamentales pour l'exécution de ce projet :

- Un protocole expérimental commun aux trois approches de modélisation.
- Un indicateur principal commun : le F1-score Macro.
- Un rapport rédigé progressivement, et non à la fin du projet.
- Aucune nouvelle expérimentation après le 11 décembre, sauf correction indispensable.

Le fil conducteur scientifique doit rester simple :

> Machine Learning classique → apprentissage automatique des features (CNN 1D) → réutilisation de features préentraînées (Transfer Learning).

J'ai volontairement écarté les activités périphériques qui ne contribuent pas directement à cette démonstration scientifique.

Hypothèses de planning : je considère que le projet débute effectivement ce 30 novembre, que la soutenance reste fixée au 15 décembre et que tu disposes de temps de travail chaque jour. Je n'ai pas encore intégré la seconde partie du retour de ton superviseur concernant la structure détaillée du rapport.

Le planning reste ambitieux. La priorité absolue est d'obtenir trois études cohérentes, correctement évaluées et documentées, plutôt qu'une multiplication des expérimentations.