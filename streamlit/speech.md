# Soutenance · Classification de battements ECG

Jean Bulté · DataScientest / Liora · Cohorte mars26

**Présentation : 20 min**, manipulations comprises. **Questions : 10 min** ensuite. Les indications « À l’écran » servent de repères et restent hors du texte prononcé. Viser environ **125 à 135 mots par minute** pendant les passages parlés, avec de courtes pauses pour lire les figures.

| Onglet | Début | Fin | Durée |
| --- | ---: | ---: | ---: |
| Introduction | 00:00 | 01:15 | 1 min 15 |
| Données | 01:15 | 03:20 | 2 min 05 |
| Augmentation | 03:20 | 05:05 | 1 min 45 |
| Protocole | 05:05 | 06:50 | 1 min 45 |
| ML classique | 06:50 | 09:25 | 2 min 35 |
| CNN 1D | 09:25 | 11:20 | 1 min 55 |
| CNN 2D | 11:20 | 13:15 | 1 min 55 |
| Sélection | 13:15 | 15:40 | 2 min 25 |
| Test | 15:40 | 16:55 | 1 min 15 |
| Interprétabilité | 16:55 | 18:00 | 1 min 05 |
| Démo | 18:00 | 18:50 | 0 min 50 |
| Conclusion | 18:50 | 20:00 | 1 min 10 |

## Introduction · 00:00–01:15

*À l’écran — Ouvrir **Introduction** et montrer le tracé ECG. Pointer « Objectif du projet », puis suivre les flèches du « Plan de la soutenance ».*

Bonjour, je suis Jean Bulté. Pour mon projet de fin de formation, je me suis intéressé à la classification de pathologies cardiaques à partir d’enregistrements ECG. Ce tracé représente l’activité électrique du cœur au fil du temps. Sa forme et son rythme donnent des indices que l’on peut exploiter pour rechercher des anomalies.

Ma question était de savoir comment mieux repérer les anomalies cardiaques les moins fréquentes tout en limitant les fausses alertes.

Je partirai des données et du protocole d’évaluation. Je comparerai ensuite le machine learning classique et les CNN 1D et 2D. La troisième étape porte sur le choix du modèle et ses résultats au test. Je terminerai par l’analyse de ses erreurs et une démonstration.

## Données · 01:15–03:20

*À l’écran — Ouvrir **Données** sur « ECG et base MIT-BIH ». Distinguer « Base MIT-BIH d’origine » et « Export utilisé dans le projet ». Pointer P, QRS et T sur le schéma, puis S et F dans le tableau des classes. Passer à « Effectifs et contrôles », comparer les effectifs de N et F, puis choisir F. Terminer sur « Trois stratégies ».*

La base MIT-BIH d’origine rassemble 48 enregistrements d’environ une demi-heure chez 47 sujets, avec deux canaux numérisés à 360 hertz. Les annotations des battements ont été relues par des cardiologues. Pour mon étude, j’utilise un export de battements déjà segmentés, à 125 hertz. Chaque ligne contient 187 amplitudes normalisées et une classe parmi cinq.

Sur le schéma, P marque l’activation des oreillettes, le complexe QRS celle des ventricules et T leur repolarisation. Le pic R sert de repère temporel. Dans le tableau, S regroupe les battements prématurés supraventriculaires et F les fusions d’un battement ventriculaire et d’un battement normal.

Je passe aux effectifs : environ 87 000 battements en apprentissage et 22 000 en test. Mes contrôles n’ont trouvé aucun signal exactement identique entre les deux fichiers. Les identifiants patients sont absents de l’export, donc la séparation des sujets reste indéterminée.

N représente près de 83 % de l’apprentissage et F moins de 1 %. Prédire toujours N donne déjà environ 83 % d’exactitude, avec un rappel nul pour les autres classes. Sur le tracé F, la zone grisée marque le remplissage par des zéros. J’ai comparé les données d’origine, la pondération des classes rares et l’ajout de variantes. C’est cette dernière stratégie que je présente maintenant.

## Augmentation · 03:20–05:05

*À l’écran — Ouvrir **Augmentation** sur « Variabilité par classe ». Passer de F à S dans « Battements par classe » et pointer les maxima et les fins de tracés. À droite, comparer les deux graphiques de synthèse superposés. Passer à « Stratégie », garder F et raccourcir puis allonger la longueur cible. Pointer l’histogramme, puis « Effet sur la forme ».*

Pourquoi modifier la durée d’un battement ? Je superpose trois battements d’une même classe, choisis en écartant les valeurs extrêmes de durée et d’instant du maximum. Les points marquent ces maxima et chaque courbe s’arrête à la fin de la partie utile. Les deux graphiques à droite résument ces différences sur tout le jeu d’apprentissage.

J’exploite cette variabilité temporelle. Je pars ici d’un battement F. Avec ce curseur, je comprime ou j’étire sa partie utile par interpolation. Les motifs gardent leur ordre. Je complète ensuite le segment à 187 échantillons avec des zéros.

À droite, l’histogramme montre les longueurs réellement observées dans la classe. Je répartis les variantes entre ces longueurs selon leurs proportions. Cela permet de rééquilibrer les effectifs tout en conservant, à l’arrondi près, la distribution des longueurs de chaque classe.

J’ai aussi vérifié l’effet sur la forme. Les différences d’amplitude entre échantillons voisins diminuent, notamment pour S. Pour évaluer le bénéfice, je mesure les performances sur des données gardées à part. Donneurs et quotas sont recalculés dans la partie apprentissage de chaque pli, avec le même protocole pour tous les modèles.

## Protocole · 05:05–06:50

*À l’écran — Ouvrir **Protocole** sur « Données et validation ». Pointer les jeux d’apprentissage et de test, puis les étapes d’un tour externe. Passer à « Choix des métriques », lire les trois encadrés avec formules, puis suivre les flèches sous « Stratégie d’entraînement et de sélection ».*

Je sépare d’abord les données d’apprentissage du test. La validation croisée se déroule sur l’apprentissage, avec les mêmes plis pour tous les modèles. À chaque tour, je réserve un pli externe à l’évaluation. Les quatre autres sont redécoupés en trois plis internes pour régler le modèle. Je réajuste ensuite la configuration retenue sur les quatre plis et je l’évalue sur le pli externe réservé. Je garde le test à part jusqu’à la sélection finale.

Pour l’aide à la relecture, je regarde le rappel, c’est-à-dire la part des battements retrouvés, et la précision, la part des signalements corrects. Pour tenir compte du déséquilibre, je commence par le F1 macro. Je calcule d’abord un F1 par classe, qui combine le rappel et la précision à poids égal. Je fais ensuite la moyenne des cinq F1. Une classe rare pèse donc autant qu’une classe fréquente.

Pour cibler les deux classes minoritaires d’intérêt, que je note C1 et C2, je moyenne leurs scores F bêta. Quand bêta dépasse un, le rappel pèse davantage. Je règle les modèles au F1 sur les plis internes, puis je les classe au F1 sur les plis externes. Je reclasse les mêmes prédictions au F2 et je règle à nouveau certains candidats avec ce critère.

## ML classique · 06:50–09:25

*À l’écran — Ouvrir **ML classique** sur « Algorithmes » et pointer les raisons du choix. Dans « Représentation », montrer la ligne MiniRocket, puis passer à « Rééquilibrage ». Dans « Réglage initial F1(all) », suivre les cases S et F de la matrice du premier modèle, puis montrer « Effet de la représentation ». Passer au reclassement et au réglage ciblé au F2(S,F). Terminer sur les scores avant et après réglage.*

J’ai croisé trois choix sur les mêmes plis. Du côté des algorithmes, la régression logistique me sert de référence linéaire. Le SVM à noyau gaussien approché permet des séparations plus souples. Avec la forêt aléatoire et XGBoost, je compare deux façons de combiner des arbres, en moyennant leurs prédictions ou en ajoutant des arbres successivement.

Pour la représentation, je compare les 187 amplitudes, une version compacte par ACP et les motifs locaux de MiniRocket. J’ai exploré MiniRocket en dehors de la formation. Des filtres courts balaient le signal à plusieurs échelles. Pour une combinaison de filtre, de dilatation et de seuil, je retiens la proportion de réponses qui dépassent ce seuil. Cela donne 336 variables par battement et permet de résumer les motifs même quand leur position varie.

Sur le dernier axe, je pars des battements d’origine. La pondération donne plus de poids aux classes rares pendant l’ajustement. L’augmentation agit sur les effectifs en ajoutant des variantes.

Au F1 macro, XGBoost avec MiniRocket sur données d’origine mène à 0,890. La diagonale de sa matrice montre qu’il reconnaît environ deux S et deux F sur trois. Si je reclasse les mêmes prédictions au F2 moyen sur S et F, la forêt aléatoire avec MiniRocket et augmentation passe en tête, à 0,759.

J’ai repris trois candidats, dont XGBoost pondéré pour son rappel plus élevé quand on privilégie les omissions. Avec trois réglages possibles par classifieur, le réglage ciblé retrouve les mêmes hyperparamètres dans les quinze évaluations. Le changement de métrique a surtout modifié le classement.

## CNN 1D · 09:25–11:20

*À l’écran — Dans **CNN 1D**, montrer les dimensions dans le schéma du compact, puis passer au résiduel et suivre le raccourci. Dans « Résultats », comparer la diagonale des deux matrices au F1(all). Passer au réglage ciblé au F2(S,F), puis au test. Terminer sur « Conclusion du benchmark ».*

Ici, le réseau apprend ses filtres directement sur les 187 amplitudes. Dans le compact, trois blocs extraient les motifs. Le max pooling retient le maximum de chaque paire sur l’axe du temps. Le schéma montre comment on passe de 187 positions à 93, puis à 46, avant de calculer une moyenne par canal.

Avec le résiduel, inspiré de Kachuee et de ses collègues, on ajoute un raccourci à chaque bloc. Sur le schéma, suivez cette branche jusqu’à l’addition. Elle transmet les réponses déjà extraites, auxquelles le bloc ajoute l’ajustement qu’il apprend. Le max pooling intervient après cette addition.

En validation externe, le résiduel d’origine mène au F1 macro à 0,923. Sur la diagonale, son rappel de S passe de 51,5 à 83,5 % par rapport au compact. Le reclassement au F2 place le résiduel augmenté en tête. Après réglage ciblé, il passe de 0,829 à 0,841, tandis que le résiduel d’origine recule. Au test, la référence augmentée reconnaît 84,5 % des S, contre 66,9 % sur données d’origine. Ce gain s’accompagne d’une hausse des fausses alertes sur les battements N.

## CNN 2D · 11:20–13:15

*À l’écran — Ouvrir **CNN 2D** sur « Scalogramme » et pointer les deux axes de la carte. Passer à « Architectures » et comparer les schémas du compact et du ResNet-18. Dans « Résultats », pointer le F2(S,F) après réglage ciblé puis les cases de la ligne F au test. Terminer sur « Conclusion du benchmark ».*

En 2D, je transforme chaque battement en une carte de 16 pseudo-fréquences par 187 instants. L’axe des fréquences fait ressortir les variations lentes et rapides et montre quand elles apparaissent. Les filtres peuvent alors combiner des motifs en temps et en fréquence. Le compact sert de référence. Sur son schéma, le max pooling réduit les deux dimensions de la carte.

J’ai adapté ResNet-18 à l’entrée à un canal. Dans ses quatre étages, le raccourci joue le même rôle qu’en 1D. Quand les dimensions changent, la projection indiquée sur le schéma les adapte pour que l’addition reste possible.

Le ResNet-18 d’origine mène au F1 macro à 0,909. Le réglage ciblé améliore les deux variantes, et l’augmentation passe de 0,781 à 0,865 au F2 en validation. Au test, comparons la ligne des vrais F dans les matrices. La référence augmentée en reconnaît 86,4 %, contre 75,9 % pour la référence d’origine. Le tableau montre aussi la hausse des fausses alertes. C’est le compromis que je vais maintenant comparer entre les familles.

## Sélection · 13:15–15:40

*À l’écran — Ouvrir **Sélection**. Pointer « Deux erreurs, deux conséquences » et « Poids dans la métrique ». Faire glisser β de 3 à 1, passer par 2 et revenir à 3. Sous le classement final, choisir ResNet-18 d’origine et XGBoost pondéré dans les matrices. Comparer les lignes S et F.*

Pour fixer la règle finale, je suis revenu à la situation d’usage. Si un battement atypique passe inaperçu, une relecture peut être retardée. Une fausse alerte a également un coût, car elle mobilise du temps, mais un examen du tracé permet souvent de la lever. Je donne donc davantage de poids au rappel de S et F, tout en conservant la précision et la charge d’alertes dans le tableau.

Dans le calcul du F-beta, un faux négatif pèse quatre fois un faux positif à bêta égal à deux, et neuf fois à bêta égal à trois. Ce sont des poids dans une métrique. Un ratio de coût clinique demanderait des données sur les décisions et les patients. Pour cette étude, j’ai retenu bêta égal à trois pour refléter la priorité donnée au rappel.

Le graphique suit les cinq finalistes réglés au F2. À bêta égal à un, le score est la moyenne du F1 de S et F. Le classement initial, lui, utilisait le F1 sur cinq classes et les prédictions du premier réglage. Dans la plage de un à trois, le ResNet-18 augmenté reste premier. À bêta égal à trois, il atteint 0,875 en validation.

Le tableau illustre le compromis. En validation, XGBoost pondéré reconnaît davantage de S et de F que le ResNet-18 sur données d’origine. Pourtant, il arrive derrière lui. La précision sur S passe d’environ 89 à 54 % entre les deux. Même un F3, qui privilégie le rappel, prend cette différence en compte.

J’ai fixé les cinq candidats et le modèle retenu sur la validation. Le test va maintenant servir à mesurer ce que ce choix donne sur les battements réservés.

## Test · 15:40–16:55

*À l’écran — Ouvrir **Test**. Lire les trois repères sous le tableau. Sur les matrices côte à côte du ResNet-18 augmenté et du CNN 1D résiduel augmenté, suivre la ligne F.*

Les cinq mêmes finalistes sont évalués sur le test après réajustement sur l’apprentissage complet. Le ResNet-18 augmenté reste premier avec 0,851 au F3, devant le CNN 1D résiduel augmenté à 0,792. Le gain concerne surtout le rappel de F, de 73,5 à 86,4 %. Les deux modèles produisent autour de six à sept alertes pour mille battements N.

Le ResNet-18 d’origine passe de la troisième à la cinquième place. Son rappel de F recule de 77,8 à 51,2 %. XGBoost pondéré atteint le même rappel de F que le ResNet augmenté, avec 34 fausses alertes pour mille N, contre près de sept.

Suivons maintenant la ligne F. Les cases hors diagonale distinguent les fusions classées N et celles classées V. Que voit le réseau dans ces battements ?

## Interprétabilité · 16:55–18:00

*À l’écran — Ouvrir **Interprétabilité**. Pointer la bande supérieure sur les cartes moyennes et le repère sur le masquage de F. Descendre sur le premier cas, F classé V, et montrer le début des deux cartes.*

J’ai utilisé Grad-CAM pour repérer les régions qui soutiennent chaque classe. Ici, je moyenne 128 battements bien classés par classe. Dans la bande haute du scalogramme, N, S et F ressortent surtout au milieu du signal utile, et V et Q au début. J’ai vérifié ces cartes en masquant certaines zones. Pour F, masquer le début de cette bande réduit davantage le score que masquer le milieu.

Regardez cette fusion classée V. Les deux cartes se recouvrent au début du tracé. En gardant la partie utile intacte et en modifiant seulement le remplissage, je récupère cet exemple et six autres fusions classées V. Pour les cinq fusions classées N, la cause reste ouverte.

## Démo · 18:00–18:50

*À l’écran — Ouvrir **Démo**, garder le premier scénario et la ligne 20223. Pointer les décisions F, V et N et cliquer sur « Relancer la prédiction ». Passer à **Conclusion** au repère 18:50.*

Passons à un autre battement, à la ligne 20 223. L’étiquette est F. Le ResNet-18 augmenté retrouve F, la version d’origine propose V et le CNN 1D résiduel propose N. Pour un outil de relecture, classer ce battement V déclencherait encore un signalement.

Je relance la prédiction. L’application transforme le tracé en scalogramme et calcule les cinq scores sur CPU avec le modèle sauvegardé. Je peux comparer son résultat à la décision archivée. Le tableau du test reste ma mesure de performance sur l’ensemble des battements.

## Conclusion · 18:50–20:00

*À l’écran — Ouvrir **Conclusion**. Pointer le F3(S,F) et la charge d’alertes. Suivre la colonne N sur les lignes S et F, puis terminer sur « Limites et perspectives ».*

Pour l’aide à la relecture, je retiens le ResNet-18 augmenté. Son F3 moyen sur S et F atteint 0,875 en validation et 0,851 au test. Regardez la colonne N. Par rapport au CNN 1D augmenté, on passe de 23 à 5 fusions qui resteraient sans signalement. Les deux modèles génèrent entre six et sept fausses alertes S ou F pour mille battements N. Le modèle retenu laisse quand même passer 66 battements S.

Avec plus de temps, je vérifierais d’abord ce résultat sur des patients indépendants. Je testerais aussi la chaîne sur des ECG continus, pour mesurer les fausses alertes par heure et juger la charge réelle de relecture. Enfin, je reprendrais le traitement du remplissage, qui suffit à modifier certaines décisions.

Merci pour votre attention.
