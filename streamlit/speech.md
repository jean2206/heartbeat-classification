# Soutenance · Classification de battements ECG

Jean Bulté · DataScientest / Liora · Cohorte mars26

**Présentation de 20 min**, manipulations comprises, suivie de **10 min de questions**. Seuls les paragraphes en texte courant sont à prononcer. Les repères *À l’écran* indiquent quand changer de vue ou laisser le temps de lire une figure. Viser **125 à 135 mots par minute** pendant les passages parlés. Les jalons à garder en tête sont l’entrée dans **Sélection à 12:05**, dans **Interprétabilité à 16:10** et dans **Démo à 19:10**.

| Onglet | Début | Fin | Durée |
| --- | ---: | ---: | ---: |
| Introduction | 00:00 | 00:55 | 0 min 55 |
| Données | 00:55 | 02:50 | 1 min 55 |
| Augmentation | 02:50 | 04:10 | 1 min 20 |
| Protocole | 04:10 | 06:05 | 1 min 55 |
| ML classique | 06:05 | 08:30 | 2 min 25 |
| CNN 1D | 08:30 | 10:15 | 1 min 45 |
| CNN 2D | 10:15 | 12:05 | 1 min 50 |
| Sélection | 12:05 | 14:35 | 2 min 30 |
| Test | 14:35 | 16:10 | 1 min 35 |
| Interprétabilité | 16:10 | 17:35 | 1 min 25 |
| Conclusion | 17:35 | 19:10 | 1 min 35 |
| Démo | 19:10 | 20:00 | 0 min 50 |

## Introduction · 00:00–00:55

*À l’écran — Sur **Introduction**, montrer le tracé, puis pointer l’objectif et les quatre étapes du plan.*

Bonjour, je suis Jean Bulté. Pour mon projet de fin de formation, je me suis intéressé à la détection d’anomalies cardiaques à partir d’enregistrements ECG. Ce tracé représente l’activité électrique du cœur au fil du temps. Sa forme et ses variations donnent des indices pour repérer des anomalies.

Ma question était la suivante. Comment mieux repérer les anomalies les moins fréquentes tout en limitant les fausses alertes ?

Je partirai des données et de la méthode d’évaluation. Je comparerai ensuite trois familles de modèles, puis je montrerai comment j’ai choisi le modèle, ce qu’il donne au test et comment on peut examiner ses décisions.

## Données · 00:55–02:50

*À l’écran — Dans **Données**, ouvrir **ECG et base MIT-BIH**. Montrer la base d’origine, l’export et le schéma ECG. Pointer S et F dans le tableau.*

La base MIT-BIH d’origine rassemble 48 enregistrements d’environ une demi-heure chez 47 sujets, avec deux canaux numérisés à 360 hertz. Je travaille sur un export déjà segmenté. Chaque ligne représente un battement avec 187 amplitudes normalisées à 125 hertz et une classe parmi cinq. Sur le schéma, P marque l’activation des oreillettes, le complexe QRS celle des ventricules, et T leur repolarisation. Dans le tableau, S désigne les battements prématurés supraventriculaires et F les fusions entre battements normaux et ventriculaires.

*À l’écran — Passer à **Effectifs et contrôles**. Pointer les compteurs d’apprentissage et de test, montrer le contraste entre les barres N et F, puis passer de N à F dans **Classe du battement affiché**. Pointer la zone grisée et l’encadré **Intégrité de l’export**.*

Sur environ 87 500 battements d’apprentissage, près de 83 % appartiennent à N et moins de 1 % à F. Prédire toujours N donne donc près de 83 % d’exactitude avec un rappel nul pour les autres classes. En passant du tracé N au tracé F, on voit comment la forme et la durée utile varient. La zone grisée indique les zéros qui complètent le battement jusqu’aux 187 échantillons.

J’ai contrôlé les dimensions, les étiquettes et les répétitions. Les contrôles montrent une absence de tracés exactement identiques entre l’apprentissage et le test. La séparation des patients reste inconnue, car l’export ne contient pas leurs identifiants. Face au déséquilibre, j’ai comparé trois stratégies. Je vais détailler celle qui ajoute des variantes.

## Augmentation · 02:50–04:10

*À l’écran — Dans **Variabilité par classe**, garder F. Pointer les maxima et les fins des trois tracés à gauche, puis les deux synthèses à droite.*

Ces trois battements F illustrent la variabilité au sein d’une classe. Le maximum d’amplitude et la fin du signal utile se décalent selon le tracé. À droite, les deux graphiques montrent cette dispersion pour chaque classe. C’est ce qui m’a donné l’idée d’étirer ou de comprimer la partie utile.

*À l’écran — Passer à **Stratégie**, garder F et déplacer une fois le curseur **Longueur cible observée dans la classe**. Montrer la variante et le repère sur l’histogramme.*

Je transforme un battement donneur par interpolation, puis je complète avec des zéros. L’histogramme sert à répartir les variantes selon les longueurs observées dans leur classe. On rééquilibre ainsi les effectifs tout en conservant, à l’arrondi près, la distribution des longueurs. L’interpolation peut atténuer certaines variations locales. Donneurs et quotas sont déterminés dans la partie apprentissage de chaque pli.

## Protocole · 04:10–06:05

*À l’écran — Dans **Données et validation**, suivre les trois encadrés de la validation imbriquée, puis montrer le bloc **Évaluation finale sur le test commun**.*

Toutes les familles utilisent les mêmes plis, stratifiés par classe. Sur les cinq plis externes, j’en réserve un pour évaluer le modèle. Je réunis les quatre autres, puis je les redécoupe en trois plis internes pour choisir les hyperparamètres des classifieurs ou le nombre d’époques des CNN. Je réajuste le modèle sur les quatre plis d’apprentissage, puis je fais les prédictions sur le pli externe réservé. À la fin des cinq tours, chaque battement d’apprentissage a une prédiction hors pli. Ces prédictions guident la sélection. Le test commun vient ensuite évaluer les finalistes.

*À l’écran — Dans **Choix des métriques**, suivre les trois encadrés, puis les flèches de la stratégie. Pointer la distinction entre **Reclassement** et **Réentraînement**.*

Le rappel répond à « quelle part des battements de cette classe ai-je retrouvée ? ». La précision répond à « parmi ceux que j’ai signalés dans cette classe, combien sont corrects ? ». Je commence par le F1, qui combine les deux à poids égal. En moyennant les cinq F1, je donne autant de poids à une classe rare qu’à une classe fréquente.

Sur l’écran, C1 et C2 représentent les deux classes d’intérêt. Dans ce projet, ce sont S et F. Je moyenne leurs scores F bêta. Une valeur de bêta supérieure à un donne plus de poids au rappel. Je peux donc d’abord reclasser au F2 les prédictions déjà obtenues au F1. Je reprends ensuite certains candidats pour modifier leur réglage interne.

## ML classique · 06:05–08:30

*À l’écran — Parcourir **Algorithmes**, **Représentation**, puis **Rééquilibrage**. S’arrêter sur la ligne **MiniRocket**.*

J’ai fait varier trois choix sur les mêmes plis. D’abord l’algorithme. La régression logistique donne une référence linéaire et le SVM à noyau gaussien approché permet des frontières plus souples. La forêt aléatoire moyenne les prédictions des arbres, tandis que XGBoost ajoute des arbres successivement pour améliorer celles de l’ensemble.

Ensuite, la représentation. Je compare le tracé brut, l’ACP qui le résume en 30 composantes et MiniRocket, que j’ai étudié en complément de la formation. MiniRocket balaie le tracé avec des filtres courts à différentes échelles. Il retient la proportion de réponses au-dessus d’un seuil. Cela donne 336 variables et permet de garder une trace d’un motif même si sa position varie légèrement.

Enfin, je compare les données d’origine, la pondération, qui augmente le poids des classes rares, et l’augmentation, qui ajoute des battements à ces classes.

*À l’écran — Dans **Résultats**, montrer le premier XGBoost au **Réglage initial F1(all)**. Sur sa matrice, pointer les cases S et F sur la diagonale. Montrer brièvement **Effet de la représentation**, puis passer au **Reclassement F2(S,F)** et au **Réglage ciblé F2(S,F)**.*

Au F1 macro, XGBoost avec MiniRocket sur données d’origine mène à 0,890. Sa matrice montre qu’il retrouve environ deux S sur trois et deux F sur trois. Le tableau par représentation montre aussi le gain de MiniRocket sur les données d’origine, à algorithme fixé.

Quand je reclasse les mêmes prédictions au F2 sur S et F, la forêt aléatoire avec MiniRocket et augmentation passe en tête, à 0,759. J’ai alors repris cette forêt, XGBoost d’origine et XGBoost pondéré. Les colonnes avant et après réglage coïncident. Avec trois réglages possibles par classifieur, j’ai retrouvé les mêmes hyperparamètres dans les quinze évaluations. Ici, le changement de métrique a surtout modifié le classement.

## CNN 1D · 08:30–10:15

*À l’écran — Dans **Architectures**, montrer le compact, puis suivre le raccourci sur le schéma du résiduel.*

Le CNN 1D apprend ses filtres directement sur les 187 amplitudes. Le compact me sert de référence. Sur le schéma, le max pooling réduit le nombre de positions en gardant le maximum de chaque paire. La moyenne temporelle résume ensuite chaque canal avant la classification.

Dans le résiduel, inspiré du réseau de Kachuee et de ses collègues, le raccourci transmet les réponses déjà extraites. La branche convolutive apprend un ajustement qui s’ajoute à ces réponses. Le bloc dispose ainsi d’un chemin direct pour transmettre ce qui lui est déjà utile.

*À l’écran — Dans **Résultats**, comparer les deux matrices d’origine au **Réglage initial F1(all)**. Au **Reclassement F2(S,F)**, pointer les stratégies augmentation et pondération, puis comparer **F2 initial** et **F2(S,F)** dans le réglage ciblé.*

Sur données d’origine, le résiduel atteint 0,923 au F1 macro et son rappel de S passe de 51,5 à 83,5 % par rapport au compact. Au reclassement F2, sa version augmentée prend la tête. La version pondérée retrouve davantage de S et de F, mais envoie plus souvent des battements N vers ces deux classes. Le réglage ciblé porte sur le résiduel d’origine et le résiduel augmenté. Le F2 de ce dernier passe de 0,829 à 0,841, tandis que celui du modèle d’origine recule.

## CNN 2D · 10:15–12:05

*À l’écran — Dans **Scalogramme**, pointer le temps et les pseudo-fréquences. Dans **Architectures**, montrer le compact puis la projection sur le schéma du ResNet-18.*

En 2D, je transforme le tracé en scalogramme. L’ondelette balaie le battement à plusieurs échelles. Sur la carte, l’axe des pseudo-fréquences fait ressortir les variations lentes et rapides, et l’axe horizontal montre quand elles apparaissent. Les filtres du réseau peuvent alors combiner des motifs sur les deux axes.

Je garde un compact comme référence. J’adapte ensuite ResNet-18 à cette carte à un seul canal. Ses raccourcis jouent le même rôle qu’en 1D. Quand les dimensions changent, la projection visible sur le schéma aligne les deux branches pour permettre l’addition.

*À l’écran — Dans **Résultats**, montrer le ResNet-18 d’origine au F1, puis le ResNet-18 augmenté au reclassement F2. Au **Réglage ciblé F2(S,F)**, pointer les deux scores de la version augmentée et la colonne des fausses alertes.*

Le ResNet-18 d’origine mène au F1 macro à 0,909. En donnant plus de poids au rappel de S et F, sa variante augmentée prend la tête. Le réglage ciblé la fait passer de 0,781 à 0,865 au F2. Les N classés S ou F passent d’environ 25 à 7 pour mille. Le gain correspond au protocole complet de réglage, qui inclut aussi un budget d’époques différent. Je peux maintenant comparer les candidats des trois familles sur les mêmes plis externes.

## Sélection · 12:05–14:35

*À l’écran — Dans **Sélection**, pointer **Deux erreurs, deux conséquences** puis **Poids dans la métrique**.*

Pour choisir le modèle final, je suis revenu à la situation d’usage. Une anomalie qui passe inaperçue peut retarder la prise en charge. Une fausse alerte entraîne une vérification supplémentaire. Je veux donc privilégier le rappel de S et F tout en tenant compte de la précision.

Dans la formule par classe, pour bêta égal à deux, le coefficient des faux négatifs vaut quatre fois celui des faux positifs. À bêta égal à trois, il vaut neuf fois ce coefficient. J’ai retenu trois pour traduire la priorité donnée au rappel dans cette étude. Déterminer le coût réel de ces erreurs demanderait des données à l’échelle des patients et de la relecture.

*À l’écran — Déplacer le curseur **Poids du rappel · β** de 3 à 1, laisser lire les courbes, puis revenir à 3. Pointer le premier rang dans **Classement final en validation à β = 3**.*

Je recalcule le score sur les prédictions de validation des modèles réglés au F2. À bêta égal à un, on retrouve la moyenne des F1 de S et de F. Le F1 macro du benchmark initial portait sur les cinq classes à l’issue du premier réglage. Parmi les cinq finalistes affichés, le ResNet-18 augmenté reste en tête entre un et trois. À trois, il obtient 0,875 en validation.

*À l’écran — Dans les matrices, sélectionner le **ResNet-18 d’origine** et **XGBoost pondéré**. Pointer leurs rappels dans les matrices, puis les fausses alertes dans le tableau.*

XGBoost pondéré retrouve davantage de S et de F que le ResNet-18 d’origine. Pourtant, il descend au classement, car ses prédictions S et F sont moins précises. Sur mille battements N, il en prédit environ 31 comme S ou F, contre 3,5 pour le ResNet-18 d’origine. Ce cas montre pourquoi je garde la précision dans le choix final. La validation désigne le ResNet-18 augmenté et les cinq configurations qui passent au test.

## Test · 14:35–16:10

*À l’écran — Dans **Test**, pointer les rangs en validation et au test, puis les encadrés sur le premier modèle et les fausses alertes. Descendre sur les matrices du **ResNet-18 augmenté** et du **CNN 1D résiduel augmenté**.*

Les cinq finalistes sont réajustés sur l’apprentissage complet, puis évalués sur les mêmes 21 892 battements de test. Le choix du modèle est déjà fixé. Le ResNet-18 augmenté reste premier, à 0,851 au F3 après 0,875 en validation. Il retrouve 85,6 % des S et 86,4 % des F.

Sur la ligne F, comparez la diagonale puis la colonne N. Par rapport au CNN 1D augmenté, le rappel de F passe de 73,5 à 86,4 %. Les fusions classées comme normales passent de 23 à 5. C’est important pour la relecture, parce que ces cinq battements risquent d’échapper au signalement.

XGBoost pondéré a le même rappel de F. Sur mille battements N, il en classe environ 34 en S ou F, contre près de 7 pour le modèle retenu. La comparaison porte sur les battements réservés de cet export. Pour savoir ce que cela donne chez de nouveaux patients, il faudra pouvoir les isoler dans les partitions. Regardons maintenant les décisions elles-mêmes.

## Interprétabilité · 16:10–17:35

*À l’écran — Dans **Grad-CAM 2D**, pointer les trois encadrés. Dans **Décisions du modèle**, comparer la fusion reconnue (**Ligne 20 223**) à celle classée N (**Ligne 20 219**).*

Grad-CAM utilise le gradient du score de F pour pondérer les dernières cartes du réseau. La carte superposée au scalogramme indique les zones qui soutiennent ce score.

Sur la fusion reconnue, la carte souligne le début du signal utile. Sur la fusion classée N, elle se concentre sur le remplissage. J’ai testé une transition vers zéro et le prolongement de la dernière amplitude. La prédiction reste N dans les deux cas. La cause de l’omission reste ouverte.

*À l’écran — Passer à **Classement des régions** et pointer le tiers central pour F.*

Sur les cartes moyennes des battements bien classés, la bande haute domine. Pour F, son tiers central concentre environ un quart de l’intensité sur moins de 7 % des pixels.

## Conclusion · 17:35–19:10

*À l’écran — Dans **Conclusion**, pointer les scores de la régression logistique et du ResNet-18 augmenté. Laisser le temps de comparer la colonne N sur les lignes S et F.*

Sur le même test, je compare le point de départ, une régression logistique sur le signal d’origine, au ResNet-18 augmenté. Le F3 passe de 0,414 à 0,851. Les S classés N passent de 299 à 66, et les F de 93 à 5. Pour la relecture, c’est le gain que je retiens. Moins de battements atypiques échappent au signalement. Sur mille battements N, ceux classés S ou F passent de 2,6 à 6,7. Le gain s’accompagne de vérifications supplémentaires dont on devra mesurer la charge en conditions réelles.

*À l’écran — Suivre les trois encadrés **Apports du projet**, puis pointer **Limites et perspectives**.*

Trois choix ont orienté le projet. L’augmentation a amélioré le rappel des classes rares avec le ResNet-18. MiniRocket et les scalogrammes ont montré l’intérêt de représenter les motifs à plusieurs échelles. Enfin, la métrique a changé le classement en donnant plus de poids aux omissions. Ma priorité serait de vérifier ce résultat chez des patients indépendants. Je testerais aussi le réglage direct au F3 et j’approfondirais l’interprétabilité pour guider les améliorations du prétraitement.

## Démo · 19:10–20:00

*À l’écran — Dans **Démo**, garder le premier scénario, la ligne **20 223** et le **ResNet-18 augmenté**. Montrer le tracé et les décisions archivées, puis cliquer sur **Relancer la prédiction**. Pointer la décision rechargée dès qu’elle s’affiche. Si le rejeu prend du temps, garder l’archive visible et ouvrir les questions à 20:00.*

Je termine avec la fusion de la ligne 20 223, celle dont on a vu la carte. À gauche, on voit le tracé annoté F. À droite, le ResNet-18 augmenté prédit F, le ResNet-18 d’origine V et le CNN 1D résiduel N.

Je relance la prédiction. Le prototype recharge le modèle sur CPU, transforme le tracé en scalogramme et compare la nouvelle décision à l’archive.

Merci pour votre attention.
