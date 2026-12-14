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
| Test | 15:40 | 17:05 | 1 min 25 |
| Démo | 17:05 | 18:50 | 1 min 45 |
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

*À l’écran — Ouvrir **ML classique**. Pointer « 36 configurations » et « MiniRocket en 336 variables ». Garder « Toutes », montrer le F1 et les rappels de S/F, puis « Reclassement F2(S,F) » et « Réglage ciblé F2(S,F) ». Terminer sur les « 15 concordances sur 15 ».*

Pour établir une référence, j’ai construit un plan à trois axes. J’ai comparé une régression logistique, une forêt aléatoire, une approximation du SVM à noyau RBF et XGBoost. À chaque fois, le classifieur reçoit soit le signal brut, soit une projection par ACP, soit une représentation MiniRocket. Et pour chaque couple, j’essaie les données d’origine, la pondération et l’augmentation. Cela fait 36 configurations.

MiniRocket demande un mot d’explication, parce que c’est une représentation que j’ai explorée au-delà des briques standards de la formation. L’idée est de balayer le signal avec différents filtres courts. Pour chaque filtre et chaque échelle, le transformateur retient des proportions de réponses au-dessus de seuils. Le classifieur travaille sur ces proportions. Cela lui donne accès à des indices de forme locale, même si le motif arrive à des endroits un peu différents du battement.

Au F1 macro, XGBoost avec MiniRocket et les données d’origine arrive premier à 0,890. C’est une bonne référence globale. Si je lis les rappels par classe, il reconnaît néanmoins environ deux S sur trois et un peu plus de deux F sur trois. Je change maintenant la règle de classement sans toucher aux prédictions. Au F2(S,F), la forêt aléatoire MiniRocket avec augmentation prend la tête, à 0,759. La pondération de XGBoost devient aussi intéressante si on accentue encore le poids des omissions, avec davantage de fausses alertes.

J’ai ensuite repris trois candidats au réglage interne : XGBoost d’origine, XGBoost pondéré et la forêt augmentée, tous avec MiniRocket. Sur les cinq plis, je retrouve les mêmes hyperparamètres et les mêmes scores, soit quinze concordances. Les grilles étaient resserrées. Dans cet espace de recherche, le changement de critère agit donc sur le classement des modèles.

## CNN 1D · 09:25–11:20

*À l’écran — Ouvrir **CNN 1D**. S’appuyer sur « Du compact au résiduel » et montrer le schéma dans « Du signal aux cinq scores ». Revenir aux trois étapes du benchmark. Terminer sur l’encadré « Moins d’époques, plus de battements par époque ». Les courbes de détail sont disponibles sous le schéma.*

Je passe maintenant à des filtres appris. Le CNN 1D reçoit directement les 187 amplitudes. J’ai défini un réseau compact à partir des briques abordées en formation, puis pris comme deuxième référence une structure résiduelle inspirée de Kachuee et de ses collègues. Dans un bloc résiduel, les convolutions proposent un ajustement aux réponses déjà calculées et le raccourci transporte ces réponses jusqu’à l’addition. Cela permet d’empiler davantage de blocs.

Les deux architectures sont évaluées dans les trois conditions de rééquilibrage. Au F1 macro, le résiduel sur données d’origine arrive premier à 0,923. Quand je regarde S et F avec le reclassement au F2, c’est le résiduel augmenté qui mène parmi les configurations comparées. Je reprends donc les deux variantes résiduelles, avec et sans augmentation, pour choisir de nouveau leurs époques au F2.

Sur ce tableau, l’augmentation passe de 0,829 à 0,841 en validation externe. Le réseau sur données d’origine évolue dans l’autre sens, de 0,813 à 0,774. C’est un résultat important pour moi : je peux changer le critère d’arrêt, mais cela ne garantit pas un meilleur score hors pli. L’architecture et la façon de présenter les battements à l’apprentissage continuent de compter.

On voit aussi sur les courbes qu’une configuration augmentée peut s’arrêter à un nombre d’époques plus faible. Chaque époque parcourt davantage de battements. Pour interpréter le résultat, j’ai donc regardé les courbes de validation et le volume par époque ensemble.

## CNN 2D · 11:20–13:15

*À l’écran — Ouvrir **CNN 2D**. Pointer « 16 fréquences × 187 instants » et montrer un scalogramme dans « Du battement au scalogramme et au réseau 2D ». Revenir aux trois étapes du benchmark et finir sur les deux lignes du réglage ciblé.*

Avec le CNN 2D, je transforme le signal en carte. Une ondelette glisse sur le battement et mesure la présence de variations à plusieurs échelles. Les colonnes correspondent au temps et les lignes aux fréquences étudiées. Cela permet au réseau d’apprendre des motifs locaux dans les deux directions. L’entrée du modèle représente toujours un seul battement.

J’ai conservé une référence compacte et adapté ResNet-18 à cette entrée mono-canal. Son choix s’appuie sur la littérature qui combine représentations temps-fréquence et réseaux résiduels pour des tâches ECG. Je voulais mesurer l’intérêt de cette architecture sur mes propres partitions et mes cinq classes.

Comme en 1D, je croise les deux architectures avec les trois stratégies. Sur le benchmark initial, le ResNet-18 sur données d’origine mène au F1 macro, à 0,909. Le reclassement sur S et F place la version augmentée en tête des configurations analysées. Au F2 ciblé, je réévalue les deux stratégies du ResNet-18. Le modèle d’origine passe de 0,773 à 0,816 et la version augmentée de 0,781 à 0,865. Ici, le changement de protocole améliore les deux configurations.

J’ai donc maintenant des candidats qui présentent des compromis très différents. Il reste à fixer la règle selon laquelle je choisirais un modèle dans le cadre d’une aide à la lecture ECG.

## Sélection · 13:15–15:40

*À l’écran — Ouvrir **Sélection**. Pointer « Deux erreurs, deux conséquences » et « Poids dans la métrique ». Faire glisser β de 3 à 1, passer par 2 et revenir à 3. Déplier le classement final et pointer « Le rang dépend aussi de la précision ».*

Pour fixer la règle finale, je suis revenu à la situation d’usage. Si un battement atypique passe inaperçu, une relecture peut être retardée. Une fausse alerte a également un coût, car elle mobilise du temps, mais un examen du tracé permet souvent de la lever. Je donne donc davantage de poids au rappel de S et F, tout en conservant la précision et la charge d’alertes dans le tableau.

Dans le calcul du F-beta, un faux négatif pèse quatre fois un faux positif à bêta égal à deux, et neuf fois à bêta égal à trois. Ce sont des poids dans une métrique. Un ratio de coût clinique demanderait des données sur les décisions et les patients. Pour cette étude, j’ai retenu bêta égal à trois pour refléter la priorité donnée au rappel.

Le graphique suit les cinq finalistes réglés au F2. À bêta égal à un, le score est la moyenne du F1 de S et F. Le classement initial, lui, utilisait le F1 sur cinq classes et les prédictions du premier réglage. Dans la plage de un à trois, le ResNet-18 augmenté reste premier. À bêta égal à trois, il atteint 0,875 en validation.

Le tableau illustre le compromis. En validation, XGBoost pondéré reconnaît davantage de S et de F que le ResNet-18 sur données d’origine. Pourtant, il arrive derrière lui. La précision sur S passe d’environ 89 à 54 % entre les deux. Même un F3, qui privilégie le rappel, prend cette différence en compte.

J’ai fixé les cinq candidats et le modèle retenu sur la validation. Le test va maintenant servir à mesurer ce que ce choix donne sur les battements réservés.

## Test · 15:40–17:05

*À l’écran — Ouvrir **Test**. Lire les trois repères sous le tableau. Déplier la matrice du ResNet augmenté et suivre la ligne F.*

Les cinq mêmes finalistes sont évalués sur le test après réajustement sur l’apprentissage complet. Le ResNet-18 augmenté reste premier avec 0,851 au F3, devant le CNN 1D résiduel augmenté à 0,792. Le gain concerne surtout le rappel de F, de 73,5 à 86,4 %. Les deux modèles produisent autour de six à sept alertes pour mille battements N.

Le ResNet-18 sur données d’origine passe de la troisième à la cinquième place. Son rappel de F recule de 77,8 à 51,2 %. Le test commun rend ce recul visible. XGBoost pondéré atteint le même rappel de F que le ResNet augmenté, avec environ 34 fausses alertes pour mille N, contre près de sept.

La diagonale de la matrice donne le rappel. Pour F, le ResNet augmenté en reconnaît environ 86 %. En dehors de la diagonale, on peut distinguer les F classés N et les F attribués à une autre anomalie.

## Démo · 17:05–18:50

*À l’écran — Ouvrir **Démo**, garder le premier scénario et la ligne 20223. Pointer le tracé, la ligne F du modèle augmenté et le repère sur les erreurs V et N. Montrer la chaîne « Rejeu CPU », puis cliquer sur « Relancer la prédiction ». Passer à **Conclusion** au repère 18:50.*

Passons à un battement, à la ligne 20 223 du test. Le tracé est à gauche et les décisions des cinq modèles à droite. L’étiquette est F. Le ResNet-18 augmenté propose F, la version d’origine V et le CNN 1D résiduel N. Classer F en V et le classer N ont des conséquences différentes si le premier objectif est de signaler le battement à la relecture.

Je relance la prédiction. L’application recharge le modèle sauvegardé, construit le scalogramme et calcule les cinq sorties sur CPU. Je peux comparer le résultat à la décision archivée. Les autres scénarios permettent d’examiner un S classé N ou une fausse alerte sur N.

Ce cas a été choisi pour rendre les décisions visibles. La mesure de performance reste le tableau calculé sur l’ensemble du test.

## Conclusion · 18:50–20:00

*À l’écran — Ouvrir **Conclusion**. Pointer les scores de validation et de test, puis les rappels et les alertes. Finir sur « Suite de l’étude ».*

Si je reviens à la question de départ, le meilleur compromis que j’obtiens dans cette étude est le ResNet-18 augmenté. Il arrive premier sur la validation avec le critère choisi, puis garde la tête au test. Il rappelle notamment davantage de battements F que le CNN 1D augmenté, avec une charge d’alertes proche.

En suivant les erreurs par classe et en séparant réglage, classement et test, j’ai pu relier le choix final à l’objectif du projet : repérer davantage de battements atypiques avec une charge d’alertes mesurable.

La prochaine étape serait de vérifier la généralisation sur des patients indépendants. Je voudrais aussi mesurer ce que représente une alerte sur un enregistrement complet et examiner ce que le remplissage et l’augmentation changent dans les décisions. Ces résultats me donnent une base pour prioriser ces vérifications.

Merci. Je peux revenir sur le réglage, sur les résultats par classe ou sur le battement de la démonstration.
