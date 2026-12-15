# Soutenance Streamlit

Parcours de 20 minutes fondé sur les notebooks 01 à 07, puis 10 minutes de questions. Les repères « À l’écran » du [discours](speech.md) indiquent quels encadrés, graphiques et tableaux montrer dans chacun des douze onglets. Les volets repliables donnent des précisions pour la répétition et les questions.

## Lancement local

Depuis la racine du dépôt, après l’[installation du projet](../README.md#installation) :

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r streamlit/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py --server.address 127.0.0.1
~~~

Ouvrir l’adresse affichée par Streamlit. Les données, les archives et les modèles sont lus dans le dépôt. Exécuter `git lfs pull` depuis sa racine si les fichiers lourds sont encore des pointeurs. Une fois les dépendances installées et les fichiers présents, les calculs présentés peuvent être consultés localement. Les liens vers les notebooks ouvrent GitHub.

## Répétition

- Dans **Données**, comparer les deux échelles et sélectionner un exemple F.
- Dans **Augmentation**, déplacer le curseur pour modifier la longueur cible du même donneur.
- Dans les trois onglets de modélisation, suivre les étapes de validation « Réglage initial F1(all) », « Reclassement F2(S,F) » et « Réglage ciblé F2(S,F) ».
- Dans **Sélection**, déplacer β et revenir à 3 pour lire le classement retenu en validation.
- Dans **Test**, examiner une matrice. Dans **Interprétabilité**, lire les cartes moyennes par classe, puis comparer les deux cartes du F classé V. Les figures proviennent des sorties enregistrées du notebook 07.
- Dans **Conclusion**, comparer la régression logistique sur le signal d’origine au ResNet-18 augmenté. Pointer la colonne N sur les lignes S et F avant de présenter les perspectives.
- Dans **Démo**, garder la ligne 20223 et relancer la prédiction du ResNet-18 augmenté. Le premier rejeu charge les poids. Les suivants réutilisent le modèle en mémoire. Les prédictions archivées restent affichées pour commenter le cas pendant le calcul.

Le prototype classe un battement déjà segmenté du test MIT-BIH. Le rejeu utilise les modèles sauvegardés sur CPU et les transformations du projet. Les valeurs du classement et des matrices proviennent des prédictions archivées du test commun. La comparaison de la conclusion utilise aussi les [prédictions archivées de la régression logistique](../results/comparison/logistic_baseline_test_predictions.npz).
