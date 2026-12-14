# Soutenance · Classification de battements ECG

Jean Bulté · DataScientest / Liora · Cohorte mars26

**Présentation : 20 min**, manipulations comprises. **Questions : 10 min** ensuite. Les indications « À l’écran » servent de repères et restent hors du texte prononcé. Viser environ **125 à 135 mots par minute** pendant les passages parlés, avec de courtes pauses pour lire les figures.

| Onglet | Début | Fin | Durée |
| --- | ---: | ---: | ---: |
| Enjeu | 00:00 | 01:15 | 1 min 15 |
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

## Enjeu · 00:00–01:15

*À l’écran — Ouvrir **Enjeu** sur « Tracé ECG ». Montrer la zone surlignée et sélectionner « Battement isolé ». Terminer sur « Reconnaître les types de battements ».*

Bonjour, je suis Jean Bulté. Je voudrais partir du tracé que vous voyez à l’écran. C’est un schéma d’électrocardiogramme, ou ECG. Il représente l’activité électrique du cœur au fil du temps. On y voit se succéder plusieurs battements.

Si je zoome sur la zone surlignée, il ne reste qu’un battement. C’est à cette échelle que j’ai travaillé. Dans mes données, chaque battement est déjà isolé et associé à l’une des cinq classes. J’ai cherché à savoir si un modèle pouvait retrouver cette classe à partir de la forme du signal.

Ce qui m’a surtout intéressé, c’est le compromis entre les battements atypiques que le modèle risque de manquer et les fausses alertes qu’il peut générer. Pour comprendre pourquoi ce compromis pèse autant dans le choix du modèle, voyons d’abord d’où viennent les données et quels battements elles contiennent.

## Données · 01:15–03:20

*À l’écran — Ouvrir **Données** sur « ECG et base MIT-BIH ». Pointer P, QRS et T sur le schéma, puis distinguer « Base MIT-BIH d’origine » et « Export utilisé dans le projet ». Passer à « Effectifs et contrôles », activer l’échelle logarithmique et choisir F. Terminer sur « Trois stratégies ».*

Avant de parler des modèles, regardons ce que représente un ECG. Il suit l’activité électrique du cœur mesurée à la surface du corps. Sur ce schéma, l’onde P correspond à l’activation des oreillettes, le complexe QRS à celle des ventricules, et l’onde T à leur repolarisation. Le pic R donne un repère de position du battement.

La base MIT-BIH d’origine rassemble 48 enregistrements d’environ une demi-heure chez 47 sujets, avec deux canaux numérisés à 360 hertz. Les annotations des battements ont été relues par des cardiologues. Pour mon étude, j’utilise un export de battements déjà segmentés, à 125 hertz. Chaque ligne contient 187 amplitudes normalisées et une classe parmi cinq.

Je passe aux effectifs : environ 87 000 battements en apprentissage et 22 000 en test. Mes contrôles n’ont trouvé aucun signal exactement identique entre les deux fichiers. Les identifiants patients sont absents de l’export, donc la séparation des sujets reste indéterminée.

N représente près de 83 % de l’apprentissage et F moins de 1 %. Prédire toujours N donne déjà environ 83 % d’exactitude, avec un rappel nul pour les autres classes. En logarithmique, on distingue mieux les petits effectifs. Sur le tracé F, la zone grisée marque le remplissage par des zéros. J’ai comparé les données d’origine, la pondération des classes rares et l’ajout de variantes. C’est cette dernière stratégie que je présente maintenant.

## Augmentation · 03:20–05:05

*À l’écran — Ouvrir **Augmentation** sur « Variabilité par classe ». Passer de F à S sur les tracés superposés et pointer les maxima et les fins de tracés. Descendre pour comparer F et S sur les deux graphiques de synthèse. Remonter à « Simulation », garder F et raccourcir puis allonger la longueur cible. Pointer l’histogramme, puis « Effet sur la forme ».*

Pourquoi modifier la durée d’un battement ? Je superpose d’abord plusieurs battements d’une même classe. Les points marquent les maxima et chaque courbe s’arrête à la fin de la partie utile. Les deux graphiques en dessous résument ces différences sur tout le jeu d’apprentissage. Chez F, le maximum arrive souvent près du début. Pour S, son instant et la longueur effective varient davantage. C’est cette variabilité temporelle que j’exploite.

Je pars ici d’un battement F. Avec ce curseur, je comprime ou j’étire sa partie utile par interpolation. Les motifs gardent leur ordre. Je complète ensuite le segment à 187 échantillons avec des zéros.

À droite, l’histogramme montre les longueurs réellement observées dans la classe. Je répartis les variantes entre ces longueurs selon leurs proportions. Cela permet de rééquilibrer les effectifs tout en conservant, à l’arrondi près, la distribution des longueurs de chaque classe.

J’ai aussi vérifié l’effet sur la forme. Les différences d’amplitude entre échantillons voisins diminuent, notamment pour S. Pour évaluer le bénéfice, je mesure les performances sur des données gardées à part. Donneurs et quotas sont recalculés dans la partie apprentissage de chaque pli, avec le même protocole pour tous les modèles.

## Protocole · 05:05–06:50

*À l’écran — Ouvrir **Protocole**. Pointer les trois niveaux et le déroulé d’un tour externe, puis les trois usages des métriques. Terminer sur « Ce que minimise le CNN ».*

Pour attribuer les écarts aux modèles et aux stratégies, j’ai utilisé les mêmes plis pour toutes les familles. Dans chacun des cinq tours externes, je réserve un pli à l’évaluation. Je découpe les battements restants en trois plis internes. C’est là que je choisis les hyperparamètres des classifieurs ou le nombre d’époques des CNN. Je réentraîne ensuite la configuration retenue sur la partie apprentissage du tour et je la mesure sur son pli externe. Le test reste à part pendant cette démarche.

J’ai distingué trois décisions. D’abord, je règle et je classe les configurations au F1 macro sur les cinq classes, que je note F1(all). Chaque classe compte pour un cinquième. Ensuite, je recalcule un F2 moyen sur S et F à partir des mêmes prédictions externes. Ce reclassement me dit ce qui change si le rappel des deux classes difficiles devient prioritaire. Je reprends ensuite certaines configurations et je change aussi le critère du réglage interne.

Enfin, je sélectionne le modèle au F3(S,F) sur les prédictions de validation des modèles réglés au F2. La raison de ce dernier choix vient du compromis métier, et je vais l’illustrer après les trois benchmarks. Sur les CNN, c’est bien l’entropie croisée qui est minimisée pendant l’apprentissage. Le F2 intervient pour choisir le nombre d’époques.

## ML classique · 06:50–09:25

*À l’écran — Ouvrir **ML classique** sur « Choix expérimentaux » et parcourir les trois tableaux. Dans « MiniRocket », passer de 1 à 2 pour la dilatation, puis bouger le seuil et montrer la PPV. Dans « Résultats », pointer les cases S et F sur la diagonale de la matrice du premier du top 5 au F1(all). Passer au reclassement, puis au réglage ciblé au F2(S,F). Terminer sur « Conclusion du benchmark ».*

J’ai croisé trois choix sur les mêmes plis. Pour le classifieur, la régression logistique sert de référence linéaire. Le SVM à noyau gaussien approché et les deux ensembles d’arbres, forêt aléatoire et XGBoost, permettent des séparations plus souples. Ensuite, je compare les 187 amplitudes, une version compacte par ACP et les motifs locaux de MiniRocket. Enfin, la pondération donne plus de poids aux classes rares. L’augmentation, elle, ajoute des variantes. Les données d’origine servent de référence. Au total, 36 configurations.

J’ai exploré MiniRocket en dehors des modules de la formation. Le filtre combine neuf amplitudes. Avec une dilatation de deux, il prend un point sur deux et couvre une fenêtre plus large. À droite, je compte les réponses qui dépassent le seuil. Leur proportion donne une variable, la PPV. Je répète ce calcul pour obtenir 336 variables par battement. Un motif peut se décaler et produire une proportion proche, car on résume les réponses sur l’ensemble du tracé.

Au F1 macro, XGBoost avec MiniRocket sur données d’origine mène à 0,890. La diagonale de sa matrice montre qu’il reconnaît environ deux S et deux F sur trois. Si je reclasse les mêmes prédictions au F2 moyen sur S et F, la forêt aléatoire avec MiniRocket et augmentation passe en tête, à 0,759.

J’ai repris trois candidats, dont XGBoost pondéré pour son rappel plus élevé quand on privilégie les omissions. Avec trois réglages possibles par classifieur, le réglage ciblé retrouve les mêmes hyperparamètres dans les quinze évaluations. Le changement de métrique a surtout modifié le classement.

## CNN 1D · 09:25–11:20

*À l’écran — Dans **CNN 1D**, passer du compact au résiduel et montrer le raccourci. Dans « Apprentissage », sélectionner le résiduel et comparer Origine et Augmentation. Dans « Résultats », montrer la diagonale des matrices au F1(all), puis les deux lignes du réglage ciblé au F2(S,F). Terminer sur « Conclusion du benchmark ».*

Ici, le réseau apprend ses filtres directement sur les 187 amplitudes. Dans le compact, trois blocs extraient les motifs et le max pooling réduit le nombre de positions. Le résiduel, inspiré de Kachuee et de ses collègues, ajoute un raccourci. Il transmet les réponses déjà extraites, auxquelles le bloc ajoute l’ajustement qu’il apprend.

Sur les courbes, les tirets montrent l’apprentissage et les traits pleins la validation interne. Le réseau réduit l’entropie croisée, et le trait vertical repère la meilleure époque en validation. Sur ce pli, le résiduel augmenté s’arrête après sept époques contre dix-neuf sur données d’origine. Une époque augmentée parcourt environ quatre fois plus de battements.

En validation externe, le résiduel d’origine mène au F1 macro à 0,923. Face au compact, le rappel de S passe de 51,5 à 83,5 %. Le reclassement au F2 place le résiduel augmenté en tête. Après réglage ciblé, il passe de 0,829 à 0,841, tandis que le résiduel d’origine recule. Au test, l’augmentation améliore surtout le rappel de S, mais elle entraîne aussi davantage de fausses alertes.

## CNN 2D · 11:20–13:15

*À l’écran — Dans **CNN 2D**, montrer le scalogramme, puis sélectionner ResNet-18. Dans « Apprentissage », sélectionner ResNet-18 et montrer la courbe pondérée. Dans « Résultats », pointer le F2(S,F) après réglage ciblé puis les cases de la ligne F au test. Terminer sur « Conclusion du benchmark ».*

En 2D, je transforme chaque battement en une carte de 16 fréquences par 187 instants. Les filtres regardent maintenant un voisinage en temps et en fréquence. Le compact sert de référence. J’ai adapté ResNet-18 à un seul canal. Dans ses quatre étages, le raccourci projette la carte quand ses dimensions changent, pour que l’addition reste possible.

Les courbes se lisent comme en 1D. Avec la pondération, la validation fluctue davantage sur ce pli. Pour le ResNet-18, les données d’origine et l’augmentation conduisent ici toutes les deux à onze époques. Le nombre d’époques dépend donc aussi du réseau et de la stratégie.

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

*À l’écran — Ouvrir **Conclusion**. Pointer le F3(S,F) en validation et au test, puis les cases S et F sur la diagonale de la matrice. Finir sur « Suite de l’étude ».*

Si je reviens à la question de départ, le modèle que je retiens est le ResNet-18 augmenté. Son F3 moyen sur S et F atteint 0,875 en validation et 0,851 au test. Sur la diagonale de la matrice, on lit les rappels au test, environ 86 % pour chacune de ces deux classes.

En suivant les erreurs par classe et en séparant réglage, classement et test, j’ai pu relier le choix final à l’objectif du projet : repérer davantage de battements atypiques avec une charge d’alertes mesurable.

La prochaine étape serait de vérifier la généralisation sur des patients indépendants. Je voudrais aussi mesurer ce que représente une alerte sur un enregistrement complet et examiner ce que le remplissage et l’augmentation changent dans les décisions. Ces résultats me donnent une base pour prioriser ces vérifications.

Merci. Je peux revenir sur le réglage, sur les résultats par classe ou sur le battement de la démonstration.
