# Classification automatique de battements ECG

*Projet de fin de formation en data science · DataScientest / Liora*

## Résumé

Cette étude compare trois approches de classification de battements ECG sur les cinq classes de l’export MIT-BIH. Elle évalue 36 configurations classiques et six configurations de CNN 1D. L’étude des scalogrammes compare un CNN 2D compact et un ResNet-18 adapté à l’ECG. Les expériences s’appuient sur une validation croisée imbriquée à cinq plis externes et trois plis internes. Le F1 macro sert au benchmark initial, le F2 moyen sur S et F au réglage ciblé et le F3 moyen sur S et F au classement final des candidats.

Le **ResNet-18 avec augmentation** arrive en tête des huit candidats en validation avec un **F3(S,F) de 0,875**. Sur les **21 892 battements du test commun**, il reste premier parmi les cinq finalistes avec **0,851**, devant le CNN 1D résiduel augmenté (**0,792**). Il reconnaît **85,6 % des S** et **86,4 % des F**, avec **6,7 fausses alertes S ou F pour 1 000 N**. Grad-CAM 2D et le masquage situent les régions qui influencent le score de chacune des cinq classes. Des modifications du remplissage à signal utile fixé font basculer certaines décisions sur S et F. L’absence d’identifiants de sujets dans les exports limite les conclusions sur la généralisation à de nouveaux patients. [Classement final][nb06] · [Interprétabilité][nb07] · [Prédictions des finalistes][test-finalistes]

Le dépôt GitHub rassemble les jeux de données, le code, les notebooks, les modèles entraînés, les résultats et le rapport. [Consulter le dépôt du projet](https://github.com/jean2206/heartbeat-classification).

## Remerciements

Je remercie tout d’abord **Romain Lesieur** pour avoir supervisé ce projet, ainsi que pour la qualité de ses interventions et sa disponibilité malgré un calendrier très serré.

Je remercie ensuite l’organisme **DataScientest / Liora** pour la qualité de la formation en Data Science que j’ai suivie au cours de ces neuf derniers mois.

Je remercie enfin **Thomas Boehler**, chef de cohorte, et **Camille Roux De Reilhac**, program manager, pour leur accompagnement durant cette formation.

## Sommaire

1. [Introduction](#1-introduction)
2. [Données et exploration](#2-données-et-exploration)
3. [Prétraitement et évaluation des modèles](#3-prétraitement-et-évaluation-des-modèles)
4. [Machine learning](#4-machine-learning)
5. [Deep learning](#5-deep-learning)
6. [Comparaison des modèles et interprétabilité](#6-comparaison-des-modèles-et-interprétabilité)
7. [Difficultés rencontrées](#7-difficultés-rencontrées)
8. [Conclusion, limites et perspectives](#8-conclusion-limites-et-perspectives)
9. [Bibliographie](#9-bibliographie)

[Annexe A · Benchmark classique](#annexe-a-résultats-détaillés-du-benchmark-classique) · [Annexe B · Calcul et parallélisme](#annexe-b-mesures-de-calcul-et-parallélisme) · [Annexe C · Scores par classe](#annexe-c-résultats-par-classe-des-cnn-et-des-modèles-finaux) · [Annexe D · Descripteurs des variantes](#annexe-d-descripteurs-des-données-augmentées) · [Annexe E · Sources du rapport](#annexe-e-correspondance-avec-les-notebooks-et-les-résultats)

## 1. Introduction

L’électrocardiogramme (ECG) représente l’activité électrique du cœur au cours du temps. L’étude porte sur une tâche supervisée à l’échelle du battement. Le modèle reçoit un segment extrait d’un enregistrement ECG et lui attribue une classe parmi cinq groupes d’annotations. L’enjeu est de distinguer des formes parfois proches malgré la variabilité au sein d’une classe, le décalage temporel de certains motifs et le fort écart d’effectif entre classes. [Kachuee et al.][kachuee] · [Analyse exploratoire][nb01]

L’objectif est de déterminer quelles représentations du signal et quelles stratégies d’apprentissage aident à repérer les anomalies cardiaques les moins fréquentes, tout en maîtrisant les fausses alertes dans un usage d’aide à la relecture. Le rapport présente d’abord les données, puis l’augmentation et le protocole d’évaluation. Il compare ensuite les classifieurs classiques, les CNN 1D et les CNN 2D. La sélection en validation, le test commun et l’interprétabilité précèdent le bilan des difficultés, des apports et des perspectives. [Benchmark classique][nb03] · [CNN 1D][nb04] · [CNN 2D][nb05] · [Comparaison finale][nb06] · [Interprétabilité][nb07]

## 2. Données et exploration

### 2.1 ECG et base MIT-BIH

L’étude utilise les battements de MIT-BIH Arrhythmia segmentés et prétraités dans l’export *ECG Heartbeat Categorization Dataset* publié par Shayan Fazeli. Le tableau 1 distingue les sujets et enregistrements de la base d’origine des effectifs de battements dans les CSV. Plusieurs segments peuvent provenir d’un même sujet. [Export Kaggle][kaggle] · [MIT-BIH, PhysioNet][mitdb] · [Kachuee et al., section II][kachuee-data]

| Caractéristique | MIT-BIH Arrhythmia |
| --- | --- |
| Sujets et enregistrements de la base d’origine | 47 sujets, 48 enregistrements |
| Fréquence d’origine | 360 Hz |
| Fréquence de l’export | 125 Hz |
| Fichiers et segments | Entraînement 87 554, test 21 892 |
| Total des segments | 109 446 |
| Classes de l’export | N, S, V, F et Q |

*Tableau 1. Périmètre de la base MIT-BIH et de son export.* [Inventaire et sources du notebook 01][nb01]

Kachuee et al. travaillent avec la dérivation II rééchantillonnée à 125 Hz. Dans MIT-BIH, la première voie est le plus souvent une dérivation II modifiée (MLII). Au niveau de l’export, une ligne comporte 187 amplitudes normalisées, dont les éventuels zéros terminaux, puis une étiquette entière. À 125 Hz, deux positions successives sont espacées de 8 ms. [Données d’origine MIT-BIH][mitdb] · [Kachuee et al., section II][kachuee-data]

Le schéma de la figure 1 situe l’onde P, associée à la dépolarisation des oreillettes, le complexe QRS, associé à celle des ventricules, et l’onde T, associée à leur repolarisation. L’intervalle entre deux pics R successifs constitue un repère utile pour comprendre la longueur des segments extraits. Les lettres des ondes du schéma et les lettres des classes du tableau 2 désignent des objets différents. [Repères ECG du notebook 01][nb01]

![Ondes P, Q, R, S et T sur un schéma de battement ECG](../visualizations/eda/composantes_ecg.png)

*Figure 1. Schéma d’un battement ECG illustrant les repères utilisés pour décrire le signal.*

### 2.2 Effectifs et contrôles

Le regroupement utilisé dans l’article de référence suit la nomenclature AAMI. La classe N comprend notamment des battements normaux, des blocs de branche et des battements d’échappement supraventriculaires. La classe Q regroupe des annotations hétérogènes, parmi lesquelles des battements stimulés et des battements inclassables. Le problème étudié est donc la reconnaissance de groupes d’annotations à partir d’un battement segmenté. [Kachuee et al., tableau I][kachuee-data]

| Code | Classe | Groupe d’annotations | Entraînement | Test |
| ---: | :---: | --- | ---: | ---: |
| 0 | N | Battements normaux et annotations associées | 72 471 | 18 118 |
| 1 | S | Battements prématurés d’origine supraventriculaire | 2 223 | 556 |
| 2 | V | Contractions prématurées et échappements ventriculaires | 5 788 | 1 448 |
| 3 | F | Fusion d’un battement ventriculaire et d’un battement normal | 641 | 162 |
| 4 | Q | Battements stimulés, fusions avec stimulation et battements inclassables | 6 431 | 1 608 |
| | **Total** | | **87 554** | **21 892** |

*Tableau 2. Effectifs de MIT-BIH par classe.* [Décompte dans le notebook 01][nb01]

Les deux fichiers MIT-BIH ont 188 colonnes. Les contrôles n’ont relevé ni amplitude manquante ou infinie, ni amplitude hors de l’intervalle [0, 1], ni signal entièrement nul ou constant. Toutes les étiquettes sont présentes et appartiennent à l’ensemble attendu. MIT-BIH contient les cinq classes dans les deux partitions. [Contrôles du notebook 01][nb01]

| Fichier | Lignes répétées | Signaux répétés |
| --- | ---: | ---: |
| MIT-BIH, entraînement | 0 | 0 |
| MIT-BIH, test | 0 | 0 |

*Tableau 3. Occurrences supplémentaires de lignes ou de signaux déjà présents dans le même fichier.* [Contrôles des répétitions et du recouvrement][nb01]

Aucun signal identique n’a été trouvé entre l’entraînement et le test MIT-BIH. Ce contrôle compare les 187 amplitudes exactement. La séparation des sujets entre les partitions demeure indéterminée, car des segments différents peuvent venir du même enregistrement ou du même sujet et les CSV ne conservent pas ces identifiants. [Contrôle de recouvrement][nb01] · [Comparaison de protocoles à l’échelle des battements et des sujets][interpatient]

### 2.3 Distribution des classes et diversité des signaux

![Distribution des classes MIT-BIH dans l’entraînement et le test](../visualizations/eda/01_distribution_classes.png)

**Figure 2. Répartition des classes.** N représente 82,77 % des battements d’entraînement et F 0,73 %. Les proportions sont proches dans le test. Une règle qui prédit systématiquement N atteint ainsi près de 83 % d’exactitude tout en manquant l’ensemble des quatre autres classes. Dans une perte qui donne le même poids à chaque observation, les erreurs sur N peuvent également peser davantage pendant l’apprentissage. [Distribution et référence majoritaire][nb01]

![Un exemple de battement pour chacune des cinq classes MIT-BIH](../visualizations/eda/exemple_battement.png)

**Figure 3. Exemples par classe sur une échelle commune.** Chaque tracé représente 187 valeurs d’un même battement. L’amplitude est normalisée et les zéros terminaux apparaissent notamment dans les segments les plus courts. Le notebook décrit les profils tels qu’ils figurent dans les CSV et estime séparément la longueur de la partie utile pour l’analyse de forme. [Exemples et statistiques des battements][nb01]

![Distributions cumulées de la longueur effective des battements](../visualizations/eda/02_longueurs_effectives.png)

**Figure 4. Longueur effective par classe.** Le dernier échantillon non nul sert de repère pour estimer la fin du signal. F présente des longueurs généralement plus courtes et S et V des distributions plus étalées. L’augmentation retient une distribution cible propre à chaque classe pour préserver cette structure. La longueur utile reste une estimation issue du format exporté et du découpage. [Exploration MIT-BIH][nb01] · [Construction des quotas d’augmentation][nb02]

![Battements Q avec un maximum précoce ou tardif](../visualizations/eda/signaux_classe_q.png)

**Figure 5. Diversité de la classe Q.** Une sélection reproductible représente trois maxima précoces et trois maxima plus tardifs. Cette figure illustre deux types de profils et ne mesure pas leur fréquence dans la classe. L’hétérogénéité des annotations de Q invite à distinguer le profil moyen des battements individuels. [Analyse de la classe Q][nb01]

![Exemples et profils moyens par classe à une même échelle](../visualizations/eda/03_profils_ecg.png)

**Figure 6. Profils individuels et moyennes par classe.** Les moyennes et écarts-types sont calculés position par position, remplissage compris. Dans les exemples N, S et V, des pics étroits se décalent d’un battement à l’autre. La moyenne peut donc les atténuer. Les bandes d’écart-type se recouvrent, tandis que Q présente deux bosses moyennes autour de 330 et 800 ms. L’observation motive l’étude de motifs locaux à différentes positions. Un recalage supplémentaire demanderait de vérifier que le repère ECG choisi correspond à la même composante d’un tracé à l’autre. [Profils et discussion du recalage][nb01]

### 2.4 Descripteurs, recouvrement et tracés atypiques

Trois descripteurs sont calculés sur la portion utile estimée. L’amplitude moyenne décrit le niveau du signal. La variation absolue moyenne mesure l’ampleur des différences entre échantillons successifs. Le troisième descripteur soustrait la variation moyenne entre 120 et 240 ms à celle observée entre 0 et 120 ms. Chaque plage couvre 15 intervalles de 8 ms. Seuls les segments assez longs pour couvrir les deux plages contribuent au troisième descripteur. [Définition et calcul des descripteurs][nb01]

| Classe | Amplitude moyenne | Variation absolue moyenne | Écart des variations | Couverture des deux plages |
| :---: | ---: | ---: | ---: | ---: |
| N | 0,2442 | 0,0375 | 0,0622 | 99,90 % |
| S | 0,3344 | 0,0422 | 0,0723 | 99,78 % |
| V | 0,3342 | 0,0271 | 0,0447 | 99,97 % |
| F | 0,2424 | 0,0405 | 0,0510 | 99,84 % |
| Q | 0,4162 | 0,0341 | 0,0532 | 100,00 % |

*Tableau 4. Médianes des descripteurs sur l’entraînement MIT-BIH et couverture de la comparaison temporelle.* [Tableau exploratoire][nb01]

![Distribution des descripteurs d’amplitude selon la classe](../visualizations/eda/04_statistiques_battements.png)

**Figure 7. Distribution des trois descripteurs.** Q a la médiane d’amplitude moyenne la plus élevée. S et V ont des amplitudes moyennes médianes proches, alors que S varie davantage entre échantillons. L’écart médian entre les deux plages est positif dans les cinq classes, avec un contraste plus marqué pour S que pour V. Le recouvrement des boîtes montre qu’aucun de ces descripteurs pris isolément ne suffit à distinguer les cinq classes. [Statistiques d’amplitude][nb01]

![Plateau, oscillations et variations précoces sur trois signaux atypiques](../visualizations/eda/05_signaux_atypiques.png)

**Figure 8. Signaux qui se distinguent par leurs descripteurs.** Un battement N présente un plateau prolongé à 1 et un autre de fortes alternances d’amplitude. Un battement Q présente une variation plus marquée en début de segment. La forme de ces exemples explique leurs valeurs extrêmes sur les descripteurs. L’origine des plateaux ou des oscillations demanderait un retour aux enregistrements. [Analyse des signaux atypiques][nb01]

![Nuage de points par classe selon l’amplitude et la variation du signal](../visualizations/eda/06_descripteurs_conjoints.png)

**Figure 9. Lecture conjointe de l’amplitude et de la variation.** À amplitude comparable, les exemples de S se situent souvent au-dessus de ceux de V en variation, avec une zone de recouvrement. La corrélation de rang entre variation absolue moyenne et écart entre les deux plages est de 0,16. Ces analyses indiquent que les mesures décrivent des aspects différents du signal. Leur apport prédictif propre reste à mesurer. [Lecture conjointe des mesures][nb01]

## 3. Prétraitement et évaluation des modèles

### 3.1 Augmentation des données

#### Construction des segments de l’export

Kachuee et al. décrivent un rééchantillonnage à 125 Hz, suivi d’un découpage en fenêtres de 10 secondes. Les amplitudes sont ramenées à l’intervalle [0, 1] dans chaque fenêtre. Des maxima locaux sont recherchés sur le signal normalisé et le seuil 0,9 sert à sélectionner les pics R candidats. La médiane des intervalles successifs entre ces pics définit une période de référence pour la fenêtre. Chaque segment extrait dure 1,2 fois cette période, puis est étendu par des zéros jusqu’à la longueur fixée. Les vérifications du projet portent sur le format des CSV et les caractéristiques observables des segments. Reconstituer le découpage d’une ligne particulière demanderait de la relier à l’enregistrement d’origine. [Méthode d’extraction, Kachuee et al.][kachuee-prep] · [Vérifications de l’export][nb01]

![Comparaison synthétique du signal à la cadence d’origine et à 125 Hz](../visualizations/eda/reechantillonnage_normalisation.png)

*Figure 10. Rééchantillonnage et normalisation illustrés sur un extrait synthétique MIT-BIH. L’échelle de normalisation est calculée sur la fenêtre entière.*

![Repérage des pics R candidats et sélection d’un segment](../visualizations/eda/extraction_battements.png)

*Figure 11. Exemple synthétique d’extraction. Un intervalle de référence de 0,80 s conduit à un segment de 0,96 s, soit 120 échantillons à 125 Hz.*

![Segment théorique de 120 échantillons et 67 zéros terminaux](../visualizations/eda/exemples_remplissage.png)

*Figure 12. Remplissage du segment jusqu’aux 187 amplitudes attendues. La frontière droite dépend de la durée du segment extrait.*

#### Variabilité par classe et choix de stratégie

Pour une même classe, l’amplitude maximale peut être atteinte à des instants différents et la durée utile varie d’un battement à l’autre. Les figures 4 à 6 illustrent cette variabilité. Elle motive l’étirement et la compression des battements minoritaires, avec des longueurs cibles tirées selon la distribution observée dans leur classe. [Variabilité des battements][nb01] · [Choix de la stratégie][nb02]

Le plan expérimental compare trois conditions. Dans la condition d’origine, chaque battement a le même poids. La pondération conserve les mêmes battements et attribue à chaque observation un poids inversement proportionnel à l’effectif de sa classe dans l’apprentissage du pli. L’augmentation conserve les observations d’origine et produit des variantes jusqu’à l’effectif de la classe majoritaire. Le sous-échantillonnage jusqu’à l’effectif de F aurait ramené N de 72 471 à 641 battements sur l’entraînement complet, réduisant fortement la diversité observée. La répétition simple constitue une référence conceptuelle pour distinguer l’effet d’un accroissement des effectifs de celui de la transformation elle-même. [Comparaison des stratégies][nb02] · [Conditions expérimentales][nb03]

Un décalage temporel risquait de tronquer les motifs aux extrémités d’un segment. Une interpolation entre deux voisins de même classe, comme dans SMOTE, risquait de mélanger des pics décalés ou une portion utile avec le remplissage de l’autre signal. L’augmentation retenue rééchantillonne la portion utile d’un donneur à la fois, ce qui conserve l’ordre temporel de ses motifs. L’interpolation modifie néanmoins leur durée et peut changer l’ampleur de certaines variations. [Chawla et al.][smote] · [Justification de l’augmentation retenue][nb02]

#### Génération et contrôle des variantes

Pour chaque classe minoritaire, la différence entre son effectif et celui de N détermine le nombre de variantes. Les longueurs cibles sont réparties proportionnellement à l’histogramme observé dans cette classe. L’arrondi à l’unité est compensé en attribuant les variantes restantes aux plus grandes parties décimales. Pour une longueur cible, les donneurs admissibles appartiennent à la même classe et ont une longueur différente. Ils sont parcourus dans un ordre aléatoire uniforme, sans remise à l’intérieur d’un passage. Un nouveau passage commence lorsque tous ont été utilisés et que le quota n’est pas atteint. La portion utile est étirée ou comprimée jusqu’à la longueur cible, puis complétée par des zéros. Si la classe ne présente qu’une longueur, la procédure prévoit la copie des donneurs. [Détail de l’algorithme][nb02] · [Implémentation][preprocessing-code]

![Exemples de compression et d’étirement d’un battement F](figures/augmentation_exemples.png)

*Figure 13. Effet de la compression et de l’étirement sur deux donneurs de classe F. Les tracés permettent de distinguer la partie rééchantillonnée et le remplissage final.* [Exemples du notebook 02][nb02]

| Classe | Avant | Compressions | Étirements | Couples répétés | Déformation P95 | Après |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N | 72 471 | 0 | 0 | 0 | — | 72 471 |
| S | 2 223 | 34 686 | 35 562 | 13 128 | 2,952 | 72 471 |
| V | 5 788 | 33 240 | 33 443 | 0 | 2,500 | 72 471 |
| F | 641 | 35 947 | 35 883 | 49 631 | 1,936 | 72 471 |
| Q | 6 431 | 33 024 | 33 016 | 116 | 1,263 | 72 471 |

*Tableau 5. Bilan de l’augmentation sur l’intégralité de l’entraînement, hors validation croisée. Aucune copie directe n’a été produite dans cette expérience. Le P95 porte sur le plus grand du facteur d’échelle et de son inverse.* [Contrôles de génération][nb02]

L’augmentation porte l’effectif à 362 355 battements au total, avec 20 % par classe. Pour F, les 71 830 variantes correspondent à 22 199 couples distincts donneur–longueur et 49 631 utilisations supplémentaires de couples déjà observés. Le P95 de 2,952 pour S correspond à un facteur compris approximativement entre 0,34 et 2,95 pour 95 % des variantes. Les contrôles de génération couvrent les dimensions, les amplitudes, les étiquettes, les longueurs cibles, la conservation des valeurs aux extrémités utiles et la répartition des quotas. [Validation du rééquilibrage][nb02]

![Histogrammes de longueur effective avant et après augmentation](figures/augmentation_longueurs.png)

**Figure 14. Conservation des histogrammes de longueur.** Les fréquences avant et après augmentation se superposent à l’échelle du tracé. Le plus grand écart mesuré est inférieur à 0,001 point de pourcentage sur l’entraînement complet. Cette mesure valide la répartition des longueurs, tandis que les descripteurs de la figure 15 documentent les changements de forme. [Histogrammes du notebook 02][nb02]

![Médianes et quartiles des descripteurs des battements d’origine et des variantes](figures/augmentation_descripteurs.png)

**Figure 15. Effet de l’augmentation sur l’amplitude et la variation.** L’amplitude moyenne médiane évolue peu dans les quatre classes augmentées. Les médianes de variation diminuent dans chaque classe, de 0,0422 à 0,0338 pour S, de 0,0271 à 0,0250 pour V, de 0,0405 à 0,0381 pour F et de 0,0341 à 0,0313 pour Q. Cette observation motive l’évaluation de l’augmentation sur la tâche de classification, en complément des contrôles de génération. [Descripteurs des variantes][nb02]

### 3.2 Protocole d’évaluation

#### Données et validation

La validation est effectuée sur `mitbih_train.csv`. Les cinq plis externes et trois plis internes sont stratifiés par classe, avec une graine commune de 42. À chaque tour, un pli externe est réservé à l’évaluation et la partie d’apprentissage externe est redécoupée en trois plis internes. Pour visualiser le protocole sur 100 battements, 20 sont réservés au pli externe et les 80 autres sont redistribués dans les trois plis internes. Les modèles classiques comparent trois réglages sur ces plis et les CNN y choisissent le nombre d’époques. Le modèle est ensuite réajusté sur les 80 battements disponibles et évalué sur les 20 réservés. Au terme des cinq tours, chaque battement reçoit une prédiction hors pli. [Validation imbriquée, scikit-learn][nested] · [Protocole des notebooks 03 et 04][nb03] · [Entraînement des CNN][nb04]

À chaque étape, les donneurs, les quotas, les poids et les paramètres des transformations apprises sont calculés sur la partition d’apprentissage correspondante. Pendant le réglage interne, ils sont donc recalculés à partir des deux plis internes d’apprentissage. Pendant le réajustement externe, ils le sont sur l’ensemble de la partie d’apprentissage externe. Les plis de validation et le jeu de test conservent les observations d’origine. Les hyperparamètres des configurations finales sont réglés à nouveau sur trois plis de l’entraînement complet, puis le modèle final est ajusté et évalué sur les battements de `mitbih_test.csv`. [Protocole de validation et sélection][nb03] · [Rééchantillonnage et fuites de données][leakage]

#### Choix des métriques

L’exactitude mesure la proportion totale de bonnes prédictions. Le rappel d’une classe est la fraction de ses battements réels correctement reconnus. La précision est la fraction de prédictions correctes parmi les battements attribués à cette classe. Le F1 d’une classe est la moyenne harmonique de son rappel et de sa précision. Le F1 macro est la moyenne des cinq F1. Chaque classe y reçoit le même poids, même si les effectifs associés sont très différents. [Référence majoritaire et indicateurs du benchmark][nb03]

Le classement au F1 macro peut favoriser un modèle qui conserve de bons résultats globaux avec des rappels plus faibles sur S et F. Pour cibler ces deux classes et faire varier l’importance donnée aux omissions, le score $F_\beta$ combine précision et rappel selon la formule suivante, appliquée séparément à chaque classe.

$$
F_\beta = \frac{(1+\beta^2)\,\mathrm{précision}\,\mathrm{rappel}}{\beta^2\,\mathrm{précision}+\mathrm{rappel}}
        = \frac{(1+\beta^2)\,VP}{(1+\beta^2)\,VP+\beta^2\,FN+FP}.
$$

Les termes $VP$, $FN$ et $FP$ désignent les vrais positifs, faux négatifs et faux positifs de la classe étudiée face aux quatre autres. Quand $\beta=1$, on retrouve le F1 de cette classe. Dans le dénominateur de chaque score par classe, les faux négatifs pèsent quatre fois plus que les faux positifs pour $\beta=2$ et neuf fois plus pour $\beta=3$. La moyenne arithmétique des scores S et F donne le même poids aux deux classes, malgré leurs effectifs différents. On la note

$$
F_{\beta}(S,F)=\frac{F_\beta(S)+F_\beta(F)}{2}
$$

On réserve $F_2(S)$ et $F_2(F)$ aux scores de chaque classe. On utilise de même $F_3(S)$ et $F_3(F)$ pour les scores par classe à $\beta=3$.

Le benchmark commence par régler et classer les configurations au F1 macro sur les cinq classes. Les mêmes prédictions de validation sont ensuite reclassées au F2(S,F). Un second réglage au F2(S,F) est effectué pour une sélection de candidats. La règle de choix finale est justifiée en section 6.1. [Définition et sensibilité au choix de $\beta$][nb03] · [Progression de la sélection][nb06]

Dans les tableaux et figures, **F1(all)** désigne le F1 macro, c’est-à-dire la moyenne des F1 des cinq classes N, S, V, F et Q. **F2(S,F)** et **F3(S,F)** désignent les moyennes des deux scores calculés séparément pour S et F.

Le F1 macro externe est calculé dans chacun des cinq plis, puis résumé par sa moyenne et son écart-type. Les métriques détaillées par classe et les matrices de validation s’appuient, elles, sur les prédictions hors pli regroupées. Dans une matrice normalisée par classe réelle, les lignes représentent les classes réelles, les colonnes les classes prédites et la diagonale indique le rappel. Un S prédit N est manqué pour la classification S et pour une lecture binaire qui oppose N aux anomalies. Un S prédit F reste mal classé dans la tâche à cinq classes, mais n’est pas pris pour N. [Lecture des matrices et du test][nb04]

La charge de fausses alertes est exprimée en nombre de battements N prédits S ou F pour 1 000 battements N. Cet indicateur mesure une conséquence particulière des erreurs de classification. Les précisions S et F incluent les erreurs provenant de toutes les autres classes. Le classement est donc lu avec les deux précisions, les deux rappels et le nombre de confusions vers N. [Indicateurs de comparaison][nb06]

L’exactitude de 93,4 % rapportée par Kachuee et al. porte sur 4 079 battements presque équilibrés entre classes. Notre test contient 21 892 battements et 82,76 % de N. La taille et la composition des deux tests diffèrent, ce qui limite l’interprétation d’une comparaison directe des exactitudes. [Kachuee et al., figure 3 et tableau II][kachuee-test] · [Effectifs du test dans le notebook 01][nb01]

## 4. Machine learning

Le benchmark croise quatre classifieurs, trois représentations du signal et trois conditions de rééquilibrage, soit 36 configurations. Les mêmes partitions et les mêmes grilles sont utilisées à classifieur fixé. Ce croisement permet d’examiner l’effet d’une représentation à classifieur et stratégie identiques, puis l’effet d’une stratégie à représentation et classifieur identiques. Une référence majoritaire complète les 36 configurations. [Plan détaillé du benchmark][nb03]

### 4.1 Algorithmes

La régression logistique multiclasse fournit une référence linéaire. La forêt aléatoire agrège les probabilités de 60 arbres entraînés sur des tirages avec remise, avec une sélection aléatoire des variables examinées lors des séparations. Le SVM à noyau gaussien approché utilise des caractéristiques de Fourier aléatoires avant une séparation linéaire. XGBoost construit successivement des arbres qui améliorent la prédiction du modèle additif. Les classifieurs utilisent des pipelines qui regroupent la représentation, la standardisation lorsque nécessaire et l’estimateur. [Modèles du projet][models-code] · [Benchmark classique][nb03] · [Chen et Guestrin][xgboost]

| Classifieur | Paramètres explorés, dans l’ordre des valeurs indiquées | Trois réglages évalués |
| --- | --- | --- |
| Régression logistique | Régularisation C | 0,1 · 1,0 · 10,0 |
| Forêt aléatoire | Profondeur maximale, taille minimale d’une feuille | (12 / 2) · (20 / 2) · (20 / 5) |
| SVM RBF approché | Régularisation C, dimension de l’approximation | (0,1 / 128) · (1,0 / 128) · (1,0 / 256) |
| XGBoost | Profondeur maximale, taux d’apprentissage, nombre d’arbres | (3 / 0,15 / 60) · (5 / 0,15 / 60) · (5 / 0,10 / 100) |

*Tableau 6. Grilles restreintes utilisées dans les plis internes.* [Valeurs et paramètres fixes][models-code]

Les trois réglages sont examinés chacun sur trois plis internes, soit neuf ajustements par configuration et par pli externe avant le réajustement correspondant. La référence majoritaire, calculée sur les mêmes plis externes, atteint **82,77 % d’exactitude** et un **F1 macro de 0,1811**. Le second score traduit l’absence de bonnes prédictions dans les quatre classes minoritaires. [Modèles, protocole et référence majoritaire][nb03]

### 4.2 Représentation

| Représentation | Entrée du classifieur | Hypothèse examinée |
| --- | --- | --- |
| Signal ECG | 187 amplitudes ordonnées, remplissage compris | Les valeurs aux positions fixes conservent le détail du tracé. |
| ACP | 30 composantes des amplitudes standardisées | Une représentation compacte peut conserver des informations utiles à la classification. |
| MiniRocket | 336 proportions calculées à partir de réponses de filtres | Des motifs locaux à différentes échelles peuvent rester reconnaissables malgré des décalages. |

*Tableau 7. Représentations comparées dans le benchmark classique.* [Implémentation des représentations][features-code] · [Description du plan d’étude][nb03]

L’ACP conserve les directions de plus forte variance dans les données d’apprentissage. Les directions les plus variables ne sont pas nécessairement les plus discriminantes. MiniRocket applique des filtres courts prédéfinis à différentes dilatations temporelles. Une variable mesure, pour un filtre et une dilatation, la proportion des réponses qui dépassent un seuil ajusté sur la partition d’apprentissage. Une telle proportion peut rester proche si un motif se décale de quelques échantillons. La variante du projet utilise 336 variables pour limiter le coût des ajustements répétés. [Dempster et al.][minirocket] · [Choix de représentation][nb03]

### 4.3 Rééquilibrage

Les trois stratégies décrites en section 3 sont évaluées pour chaque couple algorithme–représentation. Les données d’origine servent de référence. La pondération augmente la contribution des classes rares dans l’ajustement, et l’augmentation ajoute des variantes temporelles à l’apprentissage. Les partitions de validation conservent leurs effectifs d’origine. [Stratégies comparées][nb03]

### 4.4 Résultats

#### Réglage initial au F1(all)

**XGBoost avec MiniRocket sur données d’origine** obtient le meilleur F1 macro moyen, **0,8904**, avec un écart-type de 0,0096 et 97,79 % d’exactitude moyenne. À représentation fixée, XGBoost arrive en tête sur les données d’origine pour chacune des trois représentations. Avec pondération ou augmentation, la forêt aléatoire arrive en tête pour chacune des représentations. Le classement du classifieur dépend donc de la condition d’apprentissage. [Résultats des 36 configurations][ml-cv]

MiniRocket arrive en tête dans chacune des douze comparaisons entre représentations réalisées à classifieur et stratégie identiques. Le gain est particulièrement visible avec la régression logistique sur données d’origine, dont le F1 macro passe de 0,6602 avec les amplitudes à 0,8722 avec MiniRocket. L’ACP fait baisser le score par rapport au signal d’origine dans neuf comparaisons sur douze. Les trois exceptions concernent le SVM RBF approché. Ces résultats confortent l’exploitation des motifs locaux et justifient la comparaison avec des filtres appris par un CNN. [Résultats par représentation][ml-cv]

Les données d’origine donnent le meilleur F1 macro dans neuf des douze couples classifieur–représentation. La pondération améliore le F1 macro de la forêt aléatoire avec les trois représentations. L’augmentation réduit le F1 macro par rapport aux données d’origine dans les douze comparaisons, bien qu’elle puisse améliorer la reconnaissance de certaines classes. Le tableau 8 isole ce compromis avec la forêt aléatoire et MiniRocket. [Résultats par stratégie][ml-cv]

| Condition | F1(all) externe | Rappel S | Rappel F | Précision F |
| --- | ---: | ---: | ---: | ---: |
| Données d’origine | 0,8576 | 60,7 % | 52,9 % | 91,9 % |
| Pondération | 0,8721 | 75,6 % | 79,4 % | 59,2 % |
| Augmentation | 0,8470 | 80,4 % | 82,5 % | 54,8 % |

*Tableau 8. Effet du rééquilibrage pour la forêt aléatoire avec MiniRocket. Les rappels et la précision proviennent des prédictions hors pli regroupées.* [Métriques de validation][ml-cv]

L’augmentation porte le rappel F à 82,5 %, mais la précision de 54,8 % signifie qu’environ 45 % des prédictions F dans cette configuration sont attribuées à des battements d’une autre classe. La pondération obtient ici le meilleur F1 macro. Le résultat illustre que le modèle à retenir dépend à la fois de la proportion de battements manqués et de la charge induite par les prédictions erronées. Les 36 configurations et les trois planches de confusion sont détaillées en annexe A. [Scores par classe en validation][ml-cv-class]

#### Reclassement au F2(S,F)

Le meilleur modèle au F1 macro, XGBoost avec MiniRocket sur données d’origine, reconnaît 66,2 % des S et 67,9 % des F en validation. Pour examiner le compromis induit par le F1 macro, le notebook 03 recalcule le $F_\beta$ moyen sur S et F à partir des mêmes prédictions. La configuration de tête change vers $\beta^2=1{,}72$, $3{,}66$ et $6{,}43$. Les quatre premières configurations de ces zones utilisent MiniRocket. La forêt aléatoire avec augmentation arrive en tête au F2 moyen sur S et F (0,759). À $\beta=3$, XGBoost avec pondération arrive en tête (0,796). Il reconnaît 85,9 % des S et 86,0 % des F et déclenche 30,8 fausses alertes S ou F pour 1 000 N, contre 16,7 pour la forêt augmentée. Le F2 moyen sur S et F fournit ainsi un premier critère de réglage ciblé, avec un poids des omissions intermédiaire entre l’équilibre du F1 et le choix final au F3 moyen sur S et F. Les matrices par zone rendent visible le déplacement des erreurs. [Analyse de sensibilité et matrices][nb03] · [Résultats au F2 moyen sur S et F des modèles classiques][ml-f2]

#### Réglage ciblé au F2(S,F)

Un second réglage au F2 moyen sur S et F a été réalisé sur trois configurations classiques présélectionnées. Sur les cinq plis externes, il retrouve les mêmes hyperparamètres et les mêmes scores que le réglage au F1 macro, soit 15 concordances sur 15. La grille de trois valeurs candidates par classifieur borne cette observation. Elle permet de réutiliser les prédictions obtenues dans le benchmark de l’étude. [Vérification du réglage au F2 moyen sur S et F][nb03] · [Résultats par pli][ml-f2-folds]

Les 36 pipelines ont été réglés à nouveau sur trois plis du fichier d’entraînement complet, ajustés sur tout l’entraînement puis enregistrés. Pour la configuration évaluée au test, le réglage de XGBoost retient une profondeur de 5, un taux d’apprentissage de 0,10 et 100 arbres. **35 configurations sur 36** retiennent au moins une valeur sur une borne des grilles. Pour XGBoost, la forêt aléatoire et le SVM, un même réglage est retrouvé dans les 45 recherches internes de chaque classifieur. Comme les grilles sont peu étendues et font parfois varier plusieurs paramètres conjointement, ces résultats décrivent les meilleurs réglages parmi les combinaisons essayées. L’annexe A détaille le contrôle des bornes. [Rapport de sélection des pipelines][ml-selection]

## 5. Deep learning

### 5.1 CNN 1D

#### Architectures

Le CNN 1D traite chaque battement comme un signal à un canal et 187 positions temporelles. Le réseau compact constitue une référence fondée sur les briques classiques étudiées en formation. Il utilise trois blocs de convolution, normalisation par lot et activation ReLU. Le remplissage des convolutions conserve la longueur du signal dans chaque bloc. Dans les deux premiers blocs, le *max pooling* retient le maximum dans chaque fenêtre de deux positions et ramène la longueur de 187 à 93, puis à 46 positions. [Architecture compacte][nb04]

Les premières convolutions peuvent répondre à des variations rapides autour du QRS ou à un changement de pente. Le réseau résiduel de Kachuee et al. s’appuie sur les raccourcis de He et al. pour enrichir les réponses d’une couche tout en transmettant celles du bloc précédent. Pour une entrée $x$, le bloc apprend une correction $\mathcal{F}(x)$ et forme $x+\mathcal{F}(x)$ avant activation et réduction temporelle. Si la correction est faible, la somme conserve une représentation proche de l’entrée. La dérivée locale de cette addition comporte un terme identité, ce qui donne au gradient un chemin direct à travers le bloc. Dans notre architecture, une projection à 32 canaux précède cinq blocs à deux convolutions de cinq points. [Kachuee et al., section III-B][kachuee-model] · [He et al.][he] · [CNN résiduel du projet][nb04]

Des travaux récents évaluent aussi des architectures résiduelles avec attention et des modèles hybrides CNN-Transformer sur les battements de MIT-BIH. Le CNN compact sert ici de référence expérimentale issue de la formation pour évaluer l’apport d’une architecture résiduelle. La comparaison avec les scores publiés exige de tenir compte des entrées, des partitions et des métriques de chaque étude. [Zaky et al.][zaky] · [Li et al.][li]

| Architecture | Filtres et réduction temporelle | Représentation avant classification | Paramètres entraînables |
| --- | --- | ---: | ---: |
| CNN 1D compact | 16 filtres de 7 points, 32 de 5 et 64 de 3. Longueurs 187, 93, 46, 46. | 64 | 9 365 |
| CNN 1D résiduel | Projection à 32 canaux, puis cinq blocs de deux convolutions. Longueurs 187, 93, 46, 23, 11, 5. | 32 | 52 037 |

*Tableau 9. Composition des CNN 1D. Les deux modèles utilisent une moyenne globale, un dropout de 20 % à l’apprentissage et une couche linéaire à cinq sorties.* [Description et comptage des paramètres][nb04] · [Code des CNN 1D][cnn-code]

Les schémas des architectures 1D et 2D indiquent les dimensions des tenseurs par battement, de l’entrée aux cinq scores. La représentation des canaux et les vues détaillées des blocs résiduels s’inspirent du schéma de Mishra et Ashwinkumar U M. [Mishra et Ashwinkumar U M, fig. 1][mishra-fig] · [CNN 1D][nb04] · [CNN 2D][nb05]

![Cheminement d’un battement dans le CNN 1D compact](figures/cnn_1d_compact.png)

*Figure 16. CNN 1D compact.* Les deux premiers blocs réduisent la longueur de 187 à 46 positions. La moyenne sur l’axe temporel produit 64 variables avant la classification.

![Cheminement d’un battement dans le CNN 1D résiduel](figures/cnn_1d_residuel.png)

*Figure 17. CNN 1D résiduel du projet et détail d’un bloc.* Le raccourci identitaire rejoint la branche convolutive avant l’activation et le max pooling. La succession des cinq blocs réduit le signal de 187 à 5 positions. BN désigne la normalisation par lot. [Architecture de référence][kachuee-model] · [Architecture implémentée][nb04]

La moyenne globale résume chaque canal indépendamment de la position exacte d’une réponse. Dans le compact, elle moyenne les 46 positions de chacun des 64 canaux. Pendant l’apprentissage, le dropout met aléatoirement à zéro chaque variable avec une probabilité de 20 %. La couche linéaire calcule cinq scores bruts. L’*argmax* donne la classe au score le plus élevé, qui est aussi celle de probabilité maximale après *softmax*. L’apprentissage optimise l’entropie croisée avec Adam, des lots de 256 et un taux d’apprentissage de 0,001. La pondération modifie la contribution des classes à la perte d’apprentissage. [Réglages et environnement][nb04]

#### Résultats

##### Réglage initial au F1(all)

Sur chaque pli interne, le F1 macro de validation est suivi jusqu’à 20 époques, avec un arrêt après quatre époques consécutives sans amélioration. La médiane des trois meilleures époques fixe le nombre d’époques de réentraînement de la configuration sur la partie d’apprentissage externe. Le protocole est identique pour les deux architectures et les trois stratégies. Il produit 30 évaluations externes, avec des battements et des variantes identiques à stratégie égale. [Protocole des CNN 1D][nb04]

![Courbes de perte et de F1 macro des deux CNN 1D](../results/cnn_1d/cnn_1d_learning_curves.png)

**Figure 18. Apprentissage sur le premier pli interne du premier tour externe.** Les courbes de validation sont globalement plus régulières sur données d’origine. Le résiduel atteint 0,918 au F1 macro de validation à la 15e époque et le compact 0,809 à la 19e. Avec pondération, les classes rares contribuent davantage aux mises à jour, dont l’amplitude peut varier selon leur présence dans les lots. Le F1 macro de validation du résiduel passe ainsi de 0,825 à 0,622 entre les époques 10 et 11. [Courbes et interprétation][nb04]

Sur ce pli, le résiduel augmenté atteint son maximum de validation à la 3e époque et s’arrête à la 7e après quatre époques sans amélioration. Son score d’apprentissage continue alors de progresser, ce qui suggère un surajustement aux variantes sur le pli illustré. Une époque augmentée parcourt 193 250 battements, contre 46 695 sur données d’origine. Le maximum arrive donc plus tôt en nombre d’époques, tandis que le temps total de calcul augmente. [Courbes et interprétation][nb04]

| Architecture | Stratégie de rééquilibrage | F1(all) | Écart-type du F1 | F2(S,F) | Rappel S | Rappel F | Temps par pli (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN 1D résiduel | Origine | 0,923 | 0,009 | 0,813 | 83,5 % | 76,3 % | 227,5 |
| CNN 1D résiduel | Augmentation | 0,901 | 0,017 | 0,829 | 87,6 % | 84,4 % | 922,8 |
| CNN 1D compact | Origine | 0,832 | 0,020 | 0,581 | 51,5 % | 56,3 % | 160,5 |
| CNN 1D résiduel | Pondération | 0,779 | 0,046 | 0,680 | 90,3 % | 89,1 % | 175,3 |
| CNN 1D compact | Augmentation | 0,739 | 0,049 | 0,548 | 68,2 % | 85,0 % | 384,7 |
| CNN 1D compact | Pondération | 0,596 | 0,066 | 0,384 | 82,3 % | 83,3 % | 101,7 |

*Tableau 10. Les six CNN 1D réglés au F1(all) et comparés en validation externe.* Le F2(S,F) est calculé sur les prédictions hors pli regroupées. Le temps par pli inclut les entraînements internes, leur validation et le réentraînement externe. [Synthèse CNN 1D][cnn1-cv] · [Scores du benchmark 1D][cnn1-selection-scores]

Le CNN résiduel dépasse le compact en F1 macro sur chacun des cinq plis et pour chacune des trois stratégies. Sur les données d’origine, le F1 macro moyen passe de 0,832 à 0,923 et l’écart-type passe de 0,020 à 0,009. Les rappels de S et F passent respectivement de 51,5 % à 83,5 % et de 56,3 % à 76,3 %. L’abaissement de la résolution, la profondeur et le raccourci changent ensemble entre les deux réseaux. Le résultat mesure donc l’effet de cette combinaison architecturale dans le protocole étudié. [Résultats par pli][cnn1-folds] · [Interprétation du benchmark][nb04]

Pour le résiduel, l’augmentation porte le rappel S à 87,6 % et le rappel F à 84,4 %. Les précisions correspondantes reculent de 89,0 % à 70,3 % et de 85,9 % à 75,0 %. La pondération augmente encore les rappels, mais fait chuter les précisions à 40,8 % et 29,5 %. L’augmentation porte aussi la durée moyenne du résiduel de 3 min 47 s à 15 min 23 s par pli, soit environ quatre fois plus. Le résiduel sur données d’origine est retenu pour le test sur la base de son F1 macro externe. [Scores par classe et coûts][cnn1-cv-class] · [Temps par architecture][cnn1-cv]

Les six configurations réglées au F1 macro disposent d’un fichier ajusté sur l’ensemble des données d’apprentissage. Le notebook recharge le résiduel sur données d’origine, dont l’encodeur fournit 32 variables par battement. Le fichier évalué au test a été entraîné pendant 14 époques, médiane des trois valeurs 8, 16 et 14. La reproduction du réglage sur trois plis retient 13 époques pour cette configuration. Le CSV distingue la durée du fichier conservé et celle issue du réglage reproduit. [Rapport des six modèles][cnn1-selection] · [Configuration et résultats au test][cnn1-test]

##### Reclassement au F2(S,F)

Le reclassement au F2(S,F) reprend les prédictions archivées des six configurations réglées au F1(all). Le résiduel augmenté mène avec **0,829**, devant le résiduel d’origine (**0,813**). Le résiduel pondéré est troisième (**0,680**). Ses rappels de S et F sont plus élevés, avec une précision plus faible et **56,0 fausses alertes S ou F pour 1 000 N**, contre **12,0** avec augmentation. Le compact pondéré est sixième (**0,384**). [Scores hors pli du benchmark 1D][cnn1-selection-scores]

L’analyse de sensibilité à $\beta$ du notebook 04 compare, pour chaque architecture, la référence d’origine et sa version augmentée. Parmi ces quatre configurations, le résiduel augmenté prend la première place vers $\beta=1{,}625$. Pour le compact, l’augmentation dépasse les données d’origine vers $\beta=2{,}228$. La figure 23 présente ces quatre courbes 1D aux côtés des quatre courbes 2D. [Analyse de sensibilité][nb04]

##### Réglage ciblé au F2(S,F)

Le réglage ciblé porte sur le CNN résiduel d’origine et le CNN résiduel augmenté. Il choisit l’époque au meilleur F2(S,F) sur les prédictions des trois plis internes réunies, avec 30 époques au maximum et une patience de six. Le score de sélection, l’agrégation des plis et le budget diffèrent de l’expérience au F1 macro. À gauche de la figure du notebook, les tirets indiquent l’entropie croisée sur l’apprentissage et les traits pleins la même perte en validation interne, évaluée avec les poids fixés. À droite, les points marquent l’époque retenue sur la courbe du F2(S,F) interne. [Réglage ciblé][nb04] · [Pertes et scores par époque][cnn1-f2-tuning]

Avec augmentation, le réglage ciblé améliore le F2 moyen sur S et F externe de 0,829 à **0,841**. Sur les données d’origine, il passe de 0,813 à **0,774**. La configuration augmentée atteint 87,8 % de rappel S et 86,0 % de rappel F, avec des précisions de 76,8 % et 72,8 %. Le modèle exporté est réajusté sur l’entraînement complet pendant les 19 époques retenues par le réglage interne au F2 moyen sur S et F. La section 6 compare ce modèle aux références des autres familles. [Résultats au F2 moyen sur S et F du CNN 1D][cnn1-f2] · [Sélection et entraînement final][f2-final]

### 5.2 CNN 2D

#### Scalogramme

La transformée en ondelettes continue (CWT) calcule la réponse du signal à une ondelette centrée aux différentes positions du battement, pour plusieurs échelles. Une ondelette resserrée répond à des variations plus rapides qu’une ondelette étirée. Le chapeau mexicain est retenu comme point de départ à la suite de Wang et al., dont le modèle combine les scalogrammes et des descripteurs des intervalles R-R. Dans l’expérience du projet, le CNN 2D reçoit exclusivement la carte du battement, calculée avec 16 pseudo-fréquences de 3 à 15 Hz espacées logarithmiquement. Chaque carte contient donc 16 lignes de fréquences et 187 positions temporelles. La valeur transmise est `log(1 + |C|²)`, où `C` est le coefficient d’ondelette. La transformation comprime la dynamique des réponses et conserve leur intensité locale, tandis que le signe des coefficients disparaît. [Wang et al.][wang] · [PyWavelets, transformée continue][cwt] · [Choix de la bande et des échelles][nb05]

![Signaux ECG et scalogrammes pour les cinq classes MIT-BIH](figures/scalogrammes_mit_bih.png)

**Figure 19. Signal d’origine et scalogramme par classe.** Une couleur claire indique une réponse forte sur l’échelle commune. Le trait pointillé marque le début des zéros terminaux. Pour les exemples V et F, une zone claire sur plusieurs fréquences apparaît autour de cette frontière. L’ondelette peut réagir à la fois à la fin du battement et à sa transition vers les zéros. [Lecture des scalogrammes][nb05]

La transformation est fixée avant l’entraînement et calculée séparément pour chaque battement. Les scalogrammes sont calculés sur CPU et les lots sont transférés au GPU. Les cartes du test sont calculées séparément avec les paramètres enregistrés du modèle. Le benchmark initial 2D reprend les mêmes partitions que les CNN 1D et compare les données d’origine, la pondération et l’augmentation. Les scalogrammes des variantes sont construits au sein de la partition d’apprentissage correspondante. [Construction des scalogrammes et protocole][nb05] · [Implémentation de la chaîne 2D][cnn2-code]

#### Architectures

Le CNN 2D compact sert de référence pour comparer l’apport du ResNet-18. Il transpose au scalogramme les briques du compact 1D et utilise trois blocs de 8, 16 et 32 canaux. Les filtres du premier bloc couvrent 3 lignes de fréquence et 5 positions temporelles. Ceux des deux blocs suivants couvrent des voisinages de 3 × 3. Dans les deux premiers blocs, le *max pooling* retient le maximum de chaque fenêtre de 2 × 2 sur chaque carte et réduit sa taille de 16 × 187 à 4 × 46. La moyenne adaptative résume l’axe temporel et conserve deux bandes fréquentielles par canal. Le classifieur exploite les 64 variables obtenues et le réseau compte 6 317 paramètres entraînables. [Architecture du CNN 2D compact][nb05]

![Étapes de traitement d’un scalogramme par le CNN 2D](figures/cnn_2d.png)

*Figure 20. CNN 2D compact.* Les dimensions suivent l’ordre canaux, fréquences et positions temporelles. La moyenne adaptative produit 64 variables à partir des 32 cartes de sortie.

L’expérience suivante adopte **ResNet-18**, l’architecture à 18 couches pondérées de He et al. Elle comprend une convolution d’entrée, huit blocs à deux convolutions distribués dans quatre étages et un classifieur linéaire. Sur un scalogramme, l’addition résiduelle associe des tenseurs de mêmes dimensions en canaux, fréquence et temps. Aux changements d’étage, une projection 1 × 1 avec changement de pas et normalisation par lot aligne les dimensions. L’entrée du réseau est adaptée à une carte à un canal par une convolution 3 × 5 de pas (1, 2). La réduction conserve deux positions fréquentielles avant un résumé adaptatif en (2, 1). Le classifieur exploite 1 024 variables et le réseau, initialisé aléatoirement, compte 11 173 189 paramètres. Les travaux de Xie et al. et de Mishra et Ashwinkumar U M motivent l’association entre représentations temps-fréquence et réseaux résiduels pour des tâches ECG dont les étiquettes et les protocoles diffèrent de ceux du projet. [Architecture de référence][he] · [Xie et al.][xie] · [Mishra et Ashwinkumar U M][mishra] · [Adaptation retenue][nb05]

![ResNet-18 adapté aux scalogrammes et détail de ses raccourcis résiduels](figures/cnn_2d_resnet18.png)

*Figure 21. ResNet-18 adapté aux scalogrammes ECG.* Les quatre étages contiennent chacun deux blocs. Dans le premier bloc des étages 2 à 4, la première convolution et le raccourci projeté utilisent un pas de 2 sur les deux axes. Les autres blocs utilisent un raccourci identitaire.

#### Résultats

##### Réglage initial au F1(all)

![Courbes d’entraînement et de validation du CNN 2D compact et du ResNet-18 sur un pli interne](figures/cnn_2d_apprentissage.png)

**Figure 22. Courbes des deux CNN 2D sur le premier pli interne du premier tour externe.** Les tirets indiquent l’apprentissage et les traits pleins la validation interne. Les repères verticaux indiquent les meilleures époques au F1(all). [Courbes et interprétation][nb05]

Sur le pli illustré, le ResNet-18 atteint un F1(all) de **0,922 à la 7e époque** sur données d’origine, **0,845 à la 11e** avec pondération et **0,900 à la 7e** avec augmentation. Les pertes de validation sont plus fluctuantes avec pondération. La composition des lots peut accentuer les mises à jour lorsque les classes rares ont davantage de poids dans la perte d’apprentissage. Avec augmentation, le compact s’arrête après 17 époques, contre 20 sur données d’origine. Le ResNet-18 s’arrête à la 11e dans les deux cas. Chaque époque augmentée parcourt environ quatre fois plus de battements. Le temps moyen par pli externe du compact, réglage interne compris, passe ainsi de 306 à 980 secondes. [Courbes par stratégie][nb05] · [Synthèse du benchmark 2D][cnn2-cv]

| Configuration 2D | Réglage | F1(all) | F2(S,F) | Rappel S | Rappel F | Alertes pour 1 000 N |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Compact d’origine | F1(all) | 0,773 | 0,452 | 51,3 % | 30,7 % | 4,3 |
| Compact augmenté | F1(all) | 0,660 | 0,460 | 67,9 % | 87,8 % | 117,8 |
| Compact pondéré | F1(all) | 0,629 | 0,398 | 69,8 % | 84,6 % | 147,6 |
| Compact d’origine | F2(S,F) | 0,791 | 0,511 | 53,6 % | 41,0 % | 6,4 |
| ResNet-18 d’origine | F1(all) | 0,909 | 0,773 | 80,6 % | 69,3 % | 2,7 |
| ResNet-18 augmenté | F1(all) | 0,883 | 0,781 | 90,1 % | 76,6 % | 25,3 |
| ResNet-18 pondéré | F1(all) | 0,759 | 0,635 | 91,8 % | 89,5 % | 77,5 |
| ResNet-18 d’origine | F2(S,F) | 0,920 | 0,816 | 83,1 % | 77,8 % | 3,5 |
| ResNet-18 augmenté | F2(S,F) | 0,923 | 0,865 | 90,6 % | 86,4 % | 7,3 |

*Tableau 11. Résultats 2D sur les cinq plis externes. F1(all) est moyenné par pli. Les autres mesures sont calculées sur les prédictions hors pli regroupées.* [Synthèse 2D][resnet18-summary] · [Scores par pli][resnet18-folds]

##### Reclassement au F2(S,F)

Le reclassement au F2(S,F) des six configurations réglées au F1(all) place le ResNet-18 augmenté en tête (**0,781**), devant la configuration d’origine (**0,773**). Le ResNet-18 pondéré est troisième (**0,635**). Il reconnaît **91,8 % des S** et **89,5 % des F**, avec des précisions de **33,0 %** et **25,2 %** et **77,5 fausses alertes S ou F pour 1 000 N**, contre **25,3** avec augmentation. Le compact pondéré est sixième (**0,398**). Ces deux scores pondérés proviennent du réglage initial au F1(all). [Synthèse 2D][resnet18-summary]

La sensibilité à $\beta$ du notebook 05 compare les données d’origine et augmentées pour les deux architectures. Le ResNet-18 sur données d’origine est en tête parmi ces quatre configurations jusqu’à $\beta\approx1{,}870$. Le compact d’origine devance sa variante augmentée jusqu’à $\beta\approx1{,}957$. À $\beta=2$, l’augmentation fait passer le score du compact de 0,452 à 0,460 et sa charge d’alertes de 4,3 à 117,8 pour 1 000 N. [Analyse de sensibilité][nb05] · [Synthèse 2D][resnet18-summary]

![Sensibilité du score F bêta sur S et F pour les CNN 1D et 2D, avec quatre configurations par famille](figures/sensibilite_beta_cnn.png)

**Figure 23. Sensibilité du classement des CNN au poids du rappel.** Chaque panneau compare les deux architectures sur données d’origine et augmentées à partir des prédictions hors pli du réglage au F1(all). Les traits verticaux marquent les valeurs de $\beta$ à partir desquelles la variante augmentée arrive en tête dans sa famille, vers **1,625 pour le CNN 1D résiduel** et **1,870 pour le ResNet-18**. [CNN 1D][nb04] · [CNN 2D][nb05]

##### Réglage ciblé au F2(S,F)

Un réglage complémentaire du compact 2D sur données d’origine porte son F2(S,F) externe à 0,511. [Scores de validation][resnet18-summary]

Le premier pli externe a servi à vérifier le protocole du ResNet-18. Pour chaque pli et chaque stratégie, les deux règles partagent les mêmes trajectoires internes. Le réseau est ensuite réajusté sur la partition d’apprentissage externe jusqu’aux époques retenues. Sur données d’origine, le passage au réglage F2(S,F) améliore les rappels de S et F, tandis que leurs précisions baissent de 90,9 à 89,4 % et de 86,5 à 83,9 %. À réglage F2(S,F) commun, le ResNet-18 dépasse le compact de 0,305 sur ce score et déclenche 3,5 alertes pour 1 000 N contre 6,4. [Protocole du ResNet-18][nb05] · [Scores par pli][resnet18-folds]

Le réglage ciblé a un effet plus marqué avec augmentation. La précision de S passe de 52,4 % à 81,2 % et le rappel de F gagne 9,8 points, avec une précision F qui descend de 81,0 % à 77,7 %. La charge d’alertes tombe de 25,3 à 7,3 pour 1 000 N. Le réglage retient de 10 à 20 époques selon le pli externe, contre 4 à 8 au F1 macro. Les écarts portent sur le protocole complet de réglage. Le rejeu reproduit les trajectoires du F2(S,F) et les époques retenues sur les cinq plis externes pour chacune des deux stratégies, données d’origine et augmentation. Pour la version augmentée, la perte de validation interne médiane passe de 0,163 à la première époque à 0,095 à l’époque retenue. [Réglage ciblé du ResNet-18][nb05] · [Scores et époques par pli][resnet18-folds] · [Pertes par époque][resnet18-losses]

![Entropie croisée et F2(S,F) lors du réglage interne du ResNet-18](figures/resnet18_reglage_f2.png)

**Figure 24. Courbes du réglage interne du ResNet-18.** À gauche, l’entropie croisée est tracée en tirets sur l’apprentissage et en traits pleins sur la validation interne. À droite, les points indiquent les époques retenues au F2(S,F). Chaque couleur correspond à un pli externe. [Rejeu des réglages][resnet18-loss-replay] · [Pertes et F2(S,F) par époque][resnet18-losses]

## 6. Comparaison des modèles et interprétabilité

### 6.1 Sélection en validation

Le classement initial au F1(all) réunit **45 configurations**, dont 36 classiques, trois CNN 1D résiduels et six CNN 2D. Le CNN 1D résiduel d’origine arrive en tête à **0,923**. Le ResNet-18 augmenté est cinquième avec **0,883**. Les rappels de S et F motivent un reclassement des prédictions initiales et un réglage ciblé au F2(S,F) sur **huit candidats**. Leur choix reprend les comparaisons menées dans chaque famille. [Progression du classement][nb06] · [Métriques des références initiales][f2-comparaison]

| Famille ou architecture | Configurations réglées au F2(S,F) | Raison de la présélection |
| --- | --- | --- |
| Modèles classiques avec MiniRocket | XGBoost d’origine et pondéré, forêt aléatoire augmentée | XGBoost d’origine mène au F1(all), la forêt augmentée mène au F2(S,F) et XGBoost pondéré représente un compromis orienté vers le rappel. |
| CNN 1D résiduel | Données d’origine et augmentation | Comparer la meilleure configuration 1D au F1(all) à celle qui mène au reclassement F2(S,F). |
| CNN 2D compact | Données d’origine | Conserver la référence 2D simple issue du protocole ciblé initial. |
| ResNet-18 | Données d’origine et augmentation | Comparer la configuration 2D en tête au F1(all) à celle qui mène au reclassement F2(S,F). |

*Tableau 12. Candidats au réglage ciblé au F2(S,F).* [Protocole du classement final][nb06]

Les CNN pondérés figurent dans les reclassements au F2(S,F) des notebooks 04 et 05. Leur rappel élevé s’accompagne d’une précision plus faible et de davantage de fausses alertes S ou F sur N. Le réglage ciblé des CNN résiduels porte sur les stratégies d’origine et d’augmentation. [Présélection classique][nb03] · [Reclassement des CNN 1D][nb04] · [Reclassement des CNN 2D][nb05] · [Périmètre du classement final][nb06]

Après réglage ciblé, le ResNet-18 augmenté passe de **0,781 à 0,865** au F2(S,F), devant le CNN 1D résiduel augmenté, qui passe de **0,829 à 0,841**. Les trois candidats classiques retrouvent les mêmes hyperparamètres et scores externes. Pour les CNN résiduels, le protocole ciblé change le score de sélection, l’agrégation des prédictions internes, le plafond d’époques et la patience. Les écarts mesurent l’effet de ce protocole complet. L’entraînement optimise toujours l’entropie croisée. [Réglage des modèles classiques][nb03] · [Réglage des CNN 1D][nb04] · [Réglage du ResNet-18][nb05]

Le F3(S,F) est calculé sur les prédictions hors pli issues du réglage ciblé pour classer les **huit candidats**. Le premier est retenu en validation et les **cinq premiers** sont comparés sur le test commun. [Classement final et passage au test][nb06]

Sur les mêmes plis, le compact 1D obtient un meilleur F1(all) et un meilleur F2(S,F) que le compact 2D pour chacune des deux stratégies. [Comparaison des compacts][cnn-paired]

Dans l’usage envisagé d’aide à la lecture de l’ECG, une anomalie non repérée peut retarder sa prise en charge. Une fausse alerte peut être écartée par relecture du tracé ou par un examen de confirmation, avec un coût pour le patient et l’équipe soignante. Ce compromis motive une priorité accrue au rappel de S et F. Le passage de $\beta=2$ à $\beta=3$ porte de quatre à neuf le poids des faux négatifs relativement aux faux positifs dans le dénominateur de chaque score par classe. Cette valeur traduit la priorité retenue dans l’étude à l’échelle du battement. Son application clinique demanderait de quantifier les conséquences des omissions et la charge d’alertes acceptable à l’échelle du patient. [Justification du choix de $\beta$][nb06]

![Sensibilité au poids du rappel pour les cinq finalistes après réglage ciblé](figures/sensibilite_beta_finalistes.png)

**Figure 25. Sensibilité au paramètre bêta des cinq finalistes réglés au F2(S,F).** Parmi les cinq configurations classées en tête à $\beta=3$, le ResNet-18 augmenté reste premier sur tout l’intervalle de 1 à 3. Pour bêta égal à 1, le score est la moyenne des F1 de S et F. [Analyse de sensibilité][nb06]

| Configuration | F3(S,F) | F1(all) | F2(S,F) | Rappel S | Rappel F | N prédits S ou F / 1 000 N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 augmenté | **0,875** | 0,923 | 0,865 | 90,6 % | 86,4 % | 7,3 |
| CNN 1D résiduel augmenté | 0,855 | 0,909 | 0,841 | 87,8 % | 86,0 % | 9,5 |
| ResNet-18 d’origine | 0,810 | 0,920 | 0,816 | 83,1 % | 77,8 % | 3,5 |
| XGBoost MiniRocket pondéré | 0,796 | 0,816 | 0,742 | 85,9 % | 86,0 % | 30,8 |
| Forêt MiniRocket augmentée | 0,786 | 0,847 | 0,759 | 80,4 % | 82,5 % | 16,7 |

*Tableau 13. Cinq premiers candidats au F3(S,F) parmi les huit configurations du notebook 06. Les fausses alertes ciblées comptent les battements N prédits S ou F pour 1 000 battements N.* [Classement au F3(S,F)][nb06] · [Métriques des six références initiales][f2-comparaison] · [Métriques ResNet-18][resnet18-summary]

Le ResNet-18 augmenté arrive en tête au F2(S,F) et au F3(S,F). Il classe en N **176 S sur 2 223** et **52 F sur 641**, contre **255 S** et **48 F** pour le CNN 1D résiduel augmenté. Son rappel de F est légèrement supérieur. Les deux indicateurs mesurent des erreurs différentes, car le rappel prend en compte toutes les classes prédites pour les F manqués. Le ResNet-18 produit aussi moins de fausses alertes sur les battements N que le CNN 1D, avec 7,3 contre 9,5 pour 1 000 N. [Métriques par classe et portée du classement][nb06] · [Prédictions ResNet-18][resnet18-predictions]

Le ResNet-18 d’origine devance XGBoost pondéré au F3(S,F) de validation. XGBoost rappelle davantage de S et de F. La précision du ResNet-18 atteint 89,4 % pour S et 83,9 % pour F, contre 54,2 % et 42,9 % pour XGBoost. Le F3 conserve une contribution de la précision, ce qui explique cet ordre. [Matrices des finalistes en validation][nb06]

### 6.2 Test commun

Les cinq finalistes du tableau 13 sont réajustés sur l’ensemble de `mitbih_train.csv` avec les hyperparamètres ou la durée choisis au F2(S,F) en validation interne. Les ResNet-18 sur données d’origine et avec augmentation sont réajustés pendant **8** et **16 époques**, et le CNN 1D résiduel augmenté pendant **19 époques**. Les cinq modèles prédisent les mêmes **21 892 battements** de `mitbih_test.csv`, dont 556 S et 162 F. Le rang au test compare leurs performances sur cette partition tenue à l’écart du réglage. Le choix du modèle reste fixé par la validation. [Protocole du test commun][nb06] · [Prédictions et fichiers des finalistes][test-finalistes]

Les tests complémentaires de l’annexe C.3 utilisent cette même partition. Ils apportent d’autres points de comparaison sur les mêmes battements. L’export ne contient pas les identifiants des patients. La séparation entre les personnes représentées à l’apprentissage et au test reste donc indéterminée, et les résultats portent sur le test de battements MIT-BIH. [Contrôle des partitions][nb01] · [Généralisation à de nouveaux patients][nb06] · [Tests complémentaires](#c3-tests-des-références-de-chaque-famille)

| Configuration | F3(S,F) | Rappel S | Rappel F | N prédits S ou F / 1 000 N | Rang en validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 augmenté | **0,851** | 85,6 % | 86,4 % | 6,7 | 1 |
| CNN 1D résiduel augmenté | 0,792 | 84,5 % | 73,5 % | 6,5 | 2 |
| XGBoost MiniRocket pondéré | 0,778 | 82,7 % | 86,4 % | 34,3 | 4 |
| Forêt MiniRocket augmentée | 0,768 | 75,5 % | 83,3 % | 15,3 | 5 |
| ResNet-18 d’origine | 0,641 | 72,8 % | 51,2 % | 1,3 | 3 |

*Tableau 14. Classement des cinq finalistes au F3(S,F) sur le test commun. La colonne d’alertes cible les prédictions S et F parmi les battements N.*

![Matrices de confusion du test commun pour les cinq finalistes au F3(S,F)](figures/comparaison_test_f3.png)

**Figure 26. Matrices de confusion des cinq finalistes au test.** Chaque ligne d’une matrice est normalisée par l’effectif de sa classe réelle. Les panneaux suivent le classement du tableau 14. [Prédictions archivées du test][test-finalistes]

Trois résultats structurent la lecture du test commun.

1. **Le modèle retenu reste premier.** Le ResNet-18 augmenté atteint **0,851 au F3(S,F)** après **0,875 en validation**. Le CNN 1D résiduel augmenté arrive deuxième à **0,792**.
2. **Moins de fusions sont classées normales.** Face au CNN 1D résiduel augmenté, le ResNet-18 augmenté porte le rappel de F de **73,5 % à 86,4 %**. Le nombre de F classés N passe de **23 à 5**. La précision sur F passe de 85,6 % à 74,5 %, avec respectivement **6,5** et **6,7 N prédits S ou F pour 1 000 N**.
3. **Un même rappel peut s’accompagner de charges d’alerte différentes.** XGBoost pondéré atteint lui aussi **86,4 %** de rappel sur F. Il prédit S ou F pour **34,3 battements sur 1 000 N**, contre **6,7** pour le modèle retenu.

Le ResNet-18 sur données d’origine passe de la troisième à la cinquième place. Son rappel de F recule de **77,8 % à 51,2 %**. Les scores de validation regroupent cinq ajustements distincts, tandis que le test repose sur un réajustement sur l’apprentissage complet. Les scores F1(all) et F2(S,F) au test et le détail par classe figurent en annexe C.4. [Matrices des finalistes et portée du test][nb06] · [Métriques complémentaires](#c4-jeu-de-test-des-cinq-finalistes-au-f3sf)

### 6.3 Interprétabilité du ResNet-18 augmenté

L’analyse répond à deux questions. Quelles régions du scalogramme soutiennent les prédictions pour chacune des cinq classes ? Dans quelle mesure ces régions permettent-elles de comprendre les erreurs sur S et F ? Le ResNet-18 augmenté a été retenu au F3(S,F) sur la validation. L’analyse reprend sur CPU les poids sauvegardés et les paramètres de la transformée en ondelettes. Les expériences de masquage et de modification du remplissage gardent ces poids fixes. [Protocole et cas étudiés][nb07] · [Prédictions archivées][test-finalistes]

#### Grad-CAM 2D

Grad-CAM utilise le gradient du logit de la classe cible par rapport aux activations du dernier étage résiduel. Le gradient moyen sur les positions en temps et en fréquence pondère chaque canal. La carte résulte de la somme pondérée et d’une rectification qui conserve la partie positive. Sa grille native de **2 bandes par 12 positions** est interpolée sur les **16 pseudo-fréquences et 187 positions** du scalogramme pour l’affichage. La localisation reste limitée par la résolution native. Chaque carte est normalisée par son propre maximum positif. [Article de référence][gradcam] · [Calcul des cartes][nb07]

#### Décisions du modèle

Sur le test, le ResNet-18 augmenté classe **66 S en N** et **14 S en V**. Il classe **17 F en V** et **5 F en N**. Dans l’autre sens, **95 N sont classés S** et **27 N sont classés F**. Les exemples locaux éclairent ces deux sens de l’erreur. Le F correctement reconnu à la ligne 20 223 est aussi celui repris dans la démonstration. [Matrice de confusion et exemples][nb07] · [Support de soutenance](../streamlit/README.md)

![Cartes Grad-CAM 2D pour une détection correcte de F, une omission et une fausse alerte du ResNet-18 augmenté](figures/gradcam_resnet18_cas_f.png)

**Figure 27. Trois décisions du ResNet-18 augmenté pour la classe cible F.** Le tracé se lit au-dessus du scalogramme et la zone grisée marque le remplissage terminal. Les cartes des lignes 20 223 et 7 691 illustrent deux battements de classes réelles différentes pour lesquels une région précoce soutient le score de F. [Cartes locales][nb07]

| Ligne du test | Observation | Explication de la décision |
| ---: | --- | --- |
| 20 223 | Le battement de fusion est correctement classé F. | La carte cible F met en évidence une région du signal utile avant le pic vers 540 ms. |
| 20 219 | Le battement de fusion est classé N. La carte cible F se concentre surtout sur le remplissage. | La cause reste indéterminée. Le battement reste classé N après la transition vers zéro et après le prolongement constant de la dernière amplitude utile. |
| 7 691 | Un battement normal est classé F. La carte cible F souligne le début du tracé. | Cette localisation, également observée dans la détection correcte, suggère que certains motifs précoces pourraient contribuer à la fausse alerte. |

*Tableau 15. Lecture des trois décisions illustrées pour la classe cible F.* [Cartes locales][nb07]

##### Comparaisons des cibles et tests du remplissage

![Cartes Grad-CAM 2D pour les cibles F et V sur le F classé V de la ligne 20 125](figures/gradcam_resnet18_f_classe_v.png)

**Figure 28. Deux cibles pour le même battement F classé V.** Sur la ligne 20 125, les cartes F et V se recouvrent au début du battement. La zone mise en évidence est plus étendue pour V avant le pic vers 470 ms. Le réseau attribue **41,4 % à F** et **58,6 % à V** sur ce tracé. [Comparaison des cibles F et V][nb07]

Pour quantifier le rôle du remplissage dans les cartes, l’analyse reprend les **556 vrais S et 162 vrais F du test**. Pour chaque classe réelle et chaque type de décision, elle mesure la part de l’intensité positive qui tombe dans les zéros terminaux après agrégation sur les fréquences. Les médianes de cette part sont calculées sur les cartes positives. [Synthèse des 718 battements][nb07]

| Classe réelle | Décision | Battements | Cartes positives | Carte dans les zéros terminaux | Tracé en zéros terminaux |
| :---: | --- | ---: | ---: | ---: | ---: |
| S | Correcte | 476 | 476 | 2,4 % | 42,2 % |
| S | Classé N | 66 | 63 | 4,8 % | 46,3 % |
| S | Classé V | 14 | 12 | 0,9 % | 44,4 % |
| F | Correcte | 140 | 140 | 4,9 % | 58,3 % |
| F | Classé N | 5 | 5 | 83,9 % | 58,8 % |
| F | Classé V | 17 | 17 | 16,0 % | 53,5 % |

*Tableau 16. Localisation des cartes ciblant la classe réelle et proportion de remplissage, en médiane par groupe de décision.* [Descripteurs des cartes et effectifs][nb07]

![Grad-CAM 2D du F classé N de la ligne 20 219, pour les cibles F et N](figures/gradcam_resnet18_f_classe_n.png)

**Figure 29. Deux cibles pour le même battement F classé N.** Sur la ligne 20 219, les régions les plus marquées de la carte cible F recouvrent le remplissage terminal. La carte cible N se concentre au début de la partie utile. [Comparaison des cibles F et N][nb07]

Dans le cas S classé N de la ligne 18 552, la carte ciblant S est surtout positive au début du segment et dans la bande basse. La carte ciblant N couvre davantage le milieu de la partie utile. La comparaison des cibles montre ici deux régions actives sur un même battement. [Comparaison des cibles S et N][nb07]

Chez les cinq F classés N, la part médiane de la carte ciblant F située dans les zéros terminaux atteint **83,9 %**, contre **4,9 %** chez les F reconnus. La proportion médiane de zéros dans le tracé est proche dans les deux groupes. Pour tester si cette fin de fenêtre influence effectivement la décision, deux variantes sont appliquées aux vrais S et F et aux N prédits S ou F qui comportent du remplissage. La première introduit une transition linéaire entre la dernière amplitude utile et zéro sur les huit premiers échantillons de remplissage au maximum. La seconde prolonge la dernière amplitude sur tout le remplissage. Le signal utile est conservé dans les deux variantes. Le scalogramme et les cinq logits sont ensuite recalculés. [Protocole de perturbation et variations de marge][nb07]

| Classe réelle | Prédiction initiale | Cas avec remplissage | Corrects après transition vers zéro | Corrects après prolongement constant |
| :---: | :---: | ---: | ---: | ---: |
| S | S | 419 | 411 | 408 |
| S | N | 64 | 5 | 17 |
| S | V | 13 | 2 | 1 |
| F | F | 140 | 135 | 131 |
| F | V | 17 | 7 | 2 |
| F | N | 5 | 0 | 0 |
| N | S | 87 | 22 | 11 |
| N | F | 26 | 10 | 8 |

*Tableau 17. Décisions correctes après deux modifications indépendantes du remplissage.* Les lignes initialement correctes donnent le nombre de décisions conservées. Les autres donnent le nombre de décisions corrigées. Les battements sans remplissage sont exclus, dont deux des 66 S classés N. [Résultats de l’expérience][nb07]

Le remplissage influe donc sur certaines décisions. Le prolongement constant rétablit **17 des 64 S classés N**, et la transition vers zéro corrige **7 des 17 F classés V**, dont l’exemple de la figure 28. Cette transition ramène aussi des fausses alertes à N, au prix de nouvelles erreurs sur des S et F correctement reconnus au départ. Le protocole ne couvre pas les N bien classés au départ et son effet global sur la charge d’alertes reste à mesurer. La cause des **cinq F classés N** reste ouverte malgré la présence marquée du remplissage sur leurs cartes et l’essai des deux variantes. [Bilan de l’interprétabilité][nb07]

#### Classement des régions

L’analyse compare **128 battements correctement classés par classe**, tirés avec une graine fixe. Pour ramener des segments de longueurs différentes à des régions comparables, la partie utile, qui s’arrête au dernier échantillon non nul, est divisée en trois tiers. Le remplissage terminal forme une région à part. Les 16 pseudo-fréquences sont regroupées en deux bandes, de **3,0 à 7,1 Hz** et de **7,9 à 15,0 Hz**. L’intensité positive de chaque carte est redistribuée sur ces huit régions avec un total de 100 %. La carte moyenne donne le même poids à chacun des 128 battements. [Cartes moyennes par classe][nb07]

![Cartes Grad-CAM moyennes des cinq classes par tiers du signal utile, remplissage et bande de pseudo-fréquences](figures/gradcam_resnet18_cartes_par_classe.png)

**Figure 30. Répartition moyenne de l’intensité Grad-CAM par classe.** La même échelle de couleur s’applique aux cinq panneaux. La position temporelle est exprimée relativement à la durée utile du segment. [Cartes moyennes par classe][nb07]

La région dominante se situe entre **7,9 et 15,0 Hz** pour les cinq classes, au milieu pour **N, S et F** et au début pour **V et Q**. Pour S, les deux premiers tiers ont des poids voisins dans cette bande. Pour F, le tiers médian concentre **25,7 %** de l’intensité sur **6,8 %** des pixels de la carte. La classe Q présente la part moyenne la plus élevée dans le remplissage (**12,8 %**), une région qui occupe aussi une part importante de la fenêtre. Un recalage sur des repères annotés serait nécessaire pour associer les tiers à des ondes ECG précises. [Profil des régions dominantes][nb07]

##### Vérification complémentaire par masquage

Une seconde analyse mesure combien le logit de la classe diminue quand on masque une région. On remplace les coefficients d’une fenêtre de **8 pseudo-fréquences par 16 échantillons** par la médiane de chaque pseudo-fréquence sur la partie utile. Le premier essai compare, pour un même battement, une fenêtre saillante selon Grad-CAM et une fenêtre disjointe de faible intensité dans la même bande. Deux battements ne permettent pas cette comparaison. Le second essai masque séparément le centre de chaque tiers dans chaque bande, avec une largeur réduite pour les segments courts. [Protocole de masquage et résultats complets][nb07]

| Classe | Région dominante selon Grad-CAM | Masque saillant plus influent | Région fixe la plus influente | Baisse médiane du logit |
| :---: | --- | ---: | --- | ---: |
| N | Milieu · bande haute | 58,6 % | Fin utile · bande haute | 4,95 |
| S | Milieu · bande haute | 76,4 % | Milieu · bande haute | 3,17 |
| V | Début · bande haute | 58,6 % | Début · bande basse | 3,48 |
| F | Milieu · bande haute | 34,6 % | Début · bande haute | 7,36 |
| Q | Début · bande haute | 85,9 % | Fin utile · bande basse | 11,08 |

*Tableau 18. Région dominante de Grad-CAM et sensibilité au masquage parmi les battements correctement classés.* La troisième colonne donne la proportion de battements pour lesquels masquer la fenêtre saillante réduit davantage le logit que masquer la fenêtre témoin. Les deux dernières colonnes comparent six régions fixes. [Comparaison des deux essais de masquage][nb07]

Les deux lectures convergent sur la région principale de **S**. Pour **F**, le masquage du début de la bande haute entraîne une baisse médiane de **7,36**, contre **2,33** lorsque le masque est au milieu, où Grad-CAM est le plus intense. Chez **Q**, les fenêtres saillantes individualisées diminuent davantage le score dans une grande majorité de cas, tandis que le masque fixe le plus pénalisant est en fin de signal utile. Les résultats décrivent à la fois la sensibilité locale captée par les gradients et la réaction à une substitution de coefficients qui peut produire un scalogramme atypique. [Analyse des logits et des cartes][nb07]

Pour F, la divergence entre le milieu mis en évidence par Grad-CAM et le début révélé par le masquage montre l’intérêt de confronter la carte à une modification de l’entrée. Pour les cinq F classés N, la concentration des cartes dans le remplissage a motivé deux tests directs. Les deux variantes laissent ces battements classés N, et la cause de ces omissions reste ouverte. [Synthèse de l’interprétabilité][nb07]

## 7. Difficultés rencontrées

### 7.1 Déséquilibre, hétérogénéité et validité des variantes

La rareté de F limite le nombre de formes disponibles à l’apprentissage. L’augmentation produit de nouvelles combinaisons donneur–longueur à partir des longueurs déjà observées. Les répétitions de ces couples et la modification des variations locales montrent que des effectifs égaux ne garantissent pas une diversité équivalente. La lecture conjointe du F1 macro et des métriques par classe a permis de mesurer les gains de rappel et leurs contreparties en précision. Les tracés atypiques et les annotations hétérogènes de Q illustrent une autre source de variabilité. [Contrôles des variantes][nb02] · [Tracés atypiques et classe Q][nb01] · [Compromis du CNN 1D][nb04]

### 7.2 Coût des calculs et reprise des expériences

Le pilote de parallélisme porte sur 1 000 battements. Le meilleur temps y est observé avec trois plis simultanés et quatre threads par pli. Sur l’ensemble des données, des violations d’accès natives sous Windows sont apparues lors d’ajustements concurrents. Le benchmark a repris avec un seul pli externe à la fois et six threads pour les calculs compatibles. Les ajustements utilisant `liblinear` sont sérialisés. XGBoost utilise le GPU pour l’apprentissage, tandis que la préparation des données, les transformations du benchmark classique et les prédictions restent sur CPU. Les réseaux convolutifs utilisent le GPU pour l’apprentissage, avec précision mixte bfloat16 pour ResNet-18. [Archive du pilote classique][ml-compute] · [Environnement du CNN 1D][nb04] · [Protocole du ResNet-18][nb05]

La sauvegarde progressive conserve, selon le benchmark, les hyperparamètres, les scores, les prédictions, les temps et les courbes internes. La reprise documentée du benchmark classique a duré 3 h 24 min pour terminer 48 évaluations, dont 44 avec augmentation. Les 132 précédentes avaient été relues depuis les sauvegardes. Le pic de mémoire résidente Python du passage documenté est de 4,29 Gio. Les temps détaillés du pilote et l’extrapolation figurent en annexe B. Le reclassement au F3 moyen sur S et F réemploie les prédictions existantes et ne nécessite aucune nouvelle optimisation. [Chronométrage et sauvegardes][ml-compute] · [Calcul du classement final][nb06]

### 7.3 Reproductibilité et portée du découpage

Les CSV de sélection associent chaque modèle sauvegardé à son réglage et à son fichier. L’archive finale associe les étiquettes, les prédictions et les fichiers des cinq finalistes comparés dans le notebook 06. Elle permet de reconstruire les matrices de confusion et de vérifier les décisions du ResNet-18 augmenté reproduites dans le notebook 07. Pour les CNN 2D, le fichier sauvegardé contient aussi les paramètres de la transformée en ondelettes. [Pipelines classiques][ml-selection] · [Modèles 1D][cnn1-selection] · [Modèles 2D du notebook 05][resnet18-model-selection] · [Archive des finalistes][test-finalistes]

La validation stratifiée conserve approximativement les proportions des classes et compare les modèles sur les mêmes battements. Une validation par sujet demanderait les identifiants absents des CSV. Cette limite empêche de quantifier directement la généralisation à des patients nouveaux. [Contrôle de recouvrement][nb01] · [Évaluation intra- et interpatients][interpatient]

## 8. Conclusion, limites et perspectives

### 8.1 Comparaison à la référence pour l’aide à la relecture

Le **ResNet-18 augmenté** a été retenu avec **0,875 au F3(S,F) en validation**. Pour mesurer l’écart entre le point de départ du projet et le modèle retenu, le tableau 19 les compare sur les mêmes **21 892 battements** du test. La référence est une régression logistique sur le signal ECG d’origine, sans rééquilibrage, réglée au F1(all). Le ResNet-18 utilise des scalogrammes et l’augmentation, avec un réglage au F2(S,F). [Prédictions de la référence][test-baseline] · [Prédictions du modèle retenu][test-finalistes]

| Modèle | F3(S,F) | Rappel S | Rappel F | N prédits S ou F / 1 000 N |
| --- | ---: | ---: | ---: | ---: |
| Régression logistique sur signal d’origine | 0,414 | 41,5 % | 37,7 % | 2,6 |
| ResNet-18 augmenté | **0,851** | **85,6 %** | **86,4 %** | 6,7 |

*Tableau 19. Comparaison de la référence et du modèle retenu sur le test commun. Les fausses alertes ciblées comptent les battements N prédits S ou F pour 1 000 battements N.* [Prédictions de la référence][test-baseline] · [Prédictions du modèle retenu][test-finalistes]

![Matrices de confusion de la régression logistique et du ResNet-18 augmenté sur le test commun](figures/conclusion_test_confusions.png)

**Figure 31. Matrices de confusion de la référence et du modèle retenu.** Les lignes sont normalisées par classe réelle et les pourcentages sont arrondis à l’unité. Les cases S → N et F → N indiquent les battements atypiques classés comme normaux. [Prédictions de la référence][test-baseline] · [Prédictions du modèle retenu][test-finalistes]

Le nombre de S classés N passe de **299 à 66**, et celui des F classés N de **93 à 5**. Dans un tri où toute classe prédite autre que N déclenche une relecture, une fusion classée V demeure visible pour la personne qui relit le tracé. Une fusion classée N échappe au signalement. Le recul de ces omissions répond donc à l’objectif du projet. Il s’accompagne d’une hausse de **2,6 à 6,7 N prédits S ou F pour 1 000 N**. Pour estimer la charge totale de ce tri, il faudrait également inclure les battements N prédits V ou Q. [Comparaison au test][nb06] · [Prédictions de la référence][test-baseline]

### 8.2 Apports du projet

- **Rééquilibrage des classes.** Pour le ResNet-18 réglé au F2(S,F), l’augmentation porte ce score de **0,816 à 0,865** en validation et améliore le rappel de S et de F. Les contrôles par classe montrent pourquoi le nombre de variantes et leur diversité doivent être examinés ensemble. [Contrôles des variantes][nb02] · [Résultats du ResNet-18][nb05]
- **Représentation des signaux.** MiniRocket améliore le F1 macro dans les douze comparaisons à classifieur et stratégie identiques. Les scalogrammes donnent au CNN 2D une représentation des motifs en temps et en fréquence, que Grad-CAM permet d’examiner sur des battements individuels. [Benchmark classique][nb03] · [Scalogrammes][nb05] · [Interprétabilité][nb07]
- **Choix d’une métrique adaptée.** Le CNN 1D résiduel d’origine mène le benchmark initial au F1(all) avec **0,923** en validation. Le reclassement puis le réglage ciblé au F2(S,F) rendent visibles d’autres compromis. Le F3(S,F) donne davantage de poids aux omissions tout en conservant la précision dans le choix final. [Comparaison initiale et sélection finale][nb06]

### 8.3 Limites et perspectives

Trois prolongements permettraient d’éprouver ce choix.

1. **Vérifier la généralisation à de nouveaux patients.** Les exportations utilisées ne contiennent pas d’identifiants de sujets. Repartir des enregistrements sources et reconstruire des partitions disjointes par patient permettrait d’évaluer le risque de recouvrement entre jeux. Une validation sur une cohorte externe et des intervalles d’incertitude calculés par patient compléteraient l’évaluation, en particulier pour la classe F, représentée par 162 battements au test. [Limites du découpage][nb01] · [Validation interpatients][interpatient]
2. **Réentraîner les modèles au F3(S,F).** Choisir les hyperparamètres des classifieurs et le nombre d’époques des CNN au F3(S,F) dans les plis internes, puis comparer ces modèles à ceux réglés au F2(S,F) sur les mêmes plis externes. Des grilles plus larges et des budgets de recherche comparables entre familles permettraient de vérifier la stabilité du classement. Des déformations temporelles bornées permettraient aussi d’isoler l’effet de l’augmentation. [Sélection finale][nb06] · [Contrôles des variantes][nb02] · [Bornes des grilles](#annexe-a-résultats-détaillés-du-benchmark-classique)
3. **Approfondir l’interprétabilité.** Croiser Grad-CAM, masquage et perturbations sur davantage de battements pour distinguer l’influence des motifs ECG de celle du remplissage. Comparer ensuite les traitements de fin de fenêtre sur tous les battements, y compris les N initialement bien classés, pour mesurer leur effet sur les omissions et les fausses alertes. Un recalage sur des repères ECG annotés aiderait à examiner les F classés N. [Interprétabilité][nb07]

L’évaluation porte sur des battements déjà segmentés. Une évaluation de la chaîne complète, de la segmentation au signalement, permettrait ensuite de rapporter les fausses alertes par heure d’enregistrement ou par patient. Ce cadre permettrait d’ajuster un seuil d’alerte selon la charge de relecture acceptable, puis de l’évaluer sur un jeu indépendant. [Portée de la comparaison][nb06]

### 8.4 Démonstration du prototype

Dans l’onglet **Démo** du Streamlit, sélectionner la première situation, puis la ligne **20 223** du test. Le tracé et l’annotation F apparaissent à gauche. À droite, les prédictions archivées montrent que le ResNet-18 augmenté, XGBoost pondéré et la forêt augmentée choisissent F, que le CNN 1D résiduel augmenté choisit N et que le ResNet-18 d’origine choisit V. Un même battement illustre ainsi une détection correcte, une omission et une attribution à une autre classe. [Guide de lancement du Streamlit][streamlit-demo] · [Prédictions des finalistes][test-finalistes]

Sélectionner ensuite le **ResNet-18 augmenté** et cliquer sur **Relancer la prédiction**. Le prototype recharge le modèle sur CPU, calcule le scalogramme du battement avec les paramètres sauvegardés, puis affiche la classe dont le score est maximal. L’interface compare le résultat du rejeu à la prédiction archivée. La figure 27 aide à interpréter le score de F pour ce même tracé. Ce cas illustre le fonctionnement du prototype sur un battement. Les performances comparatives portent sur l’ensemble du test commun. [Code de la démonstration](../streamlit/demo.py) · [Analyse du battement][nb07]

## 9. Bibliographie

1. Moody, G. et Mark, R. (2005). [*MIT-BIH Arrhythmia Database*, version 1.0.0][mitdb]. PhysioNet.
2. Fazeli, S. [*ECG Heartbeat Categorization Dataset*][kaggle]. Kaggle.
3. Kachuee, M., Fazeli, S. et Sarrafzadeh, M. (2018). [*ECG Heartbeat Classification: A Deep Transferable Representation*][kachuee]. IEEE ICHI.
4. Dempster, A., Schmidt, D. F. et Webb, G. I. (2021). [*MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification*][minirocket]. ACM SIGKDD.
5. Chen, T. et Guestrin, C. (2016). [*XGBoost: A Scalable Tree Boosting System*][xgboost]. ACM SIGKDD.
6. Chawla, N. V., Bowyer, K. W., Hall, L. O. et Kegelmeyer, W. P. (2002). [*SMOTE: Synthetic Minority Over-sampling Technique*][smote]. Journal of Artificial Intelligence Research.
7. Wang, T., Lu, C., Sun, Y., Yang, M., Liu, C. et Ou, C. (2021). [*Automatic ECG Classification Using Continuous Wavelet Transform and Convolutional Neural Network*][wang]. Entropy, 23(1), 119.
8. Mousavi, S. et Afghah, F. (2019). [*Inter- and intra-patient ECG heartbeat classification for arrhythmia detection: A sequence to sequence deep learning approach*][interpatient]. IEEE ICASSP.
9. Scikit-learn. [*Nested versus non-nested cross-validation*][nested].
10. Imbalanced-learn. [*Common pitfalls and recommended practices*][leakage].
11. PyWavelets. [*Continuous Wavelet Transform*][cwt].
12. He, K., Zhang, X., Ren, S. et Sun, J. (2016). [*Deep Residual Learning for Image Recognition*][he]. IEEE CVPR, 770–778.
13. Xie, J., Stavrakis, S. et Yao, B. (2024). [*Automated identification of atrial fibrillation from single-lead ECGs using multi-branching ResNet*][xie]. Frontiers in Physiology, 15, 1362185.
14. Mishra, M. et Ashwinkumar U M (2026). [*Time–Frequency Deep Learning for High-Accuracy Arrhythmia Classification: A Wavelet-Scalogram Squeeze-and-Excitation Residual Network*][mishra]. International Journal of Computer Information Systems and Industrial Management Applications, 18(6s), 639–648.
15. Selvaraju, R. R. et al. (2019). [*Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*][gradcam]. International Journal of Computer Vision.
16. Zaky et al. (2026). [*Electrocardiogram Arrhythmia Classification with SE-ResNet: Effects of Signal Windowing and Hybrid Class Balancing*][zaky].
17. Li et al. (2026). [*Physiology-guided beat-level arrhythmia classification from ECG using a CNN-transformer hybrid neural network*][li].

## Annexe A. Résultats détaillés du benchmark classique

Les tableaux A.1 à A.4 couvrent les 36 configurations. Les écarts-types décrivent les cinq scores externes. Le temps affiché est celui du réajustement externe enregistré dans le CSV, après choix du réglage. Les rappels N, S, V, F et Q et les précisions par classe sont disponibles dans les exports détaillés. [Synthèse des configurations][ml-cv] · [Métriques par classe][ml-cv-class] · [Scores et paramètres par pli][ml-folds]

### A.1 Régression logistique

| Représentation | Stratégie | F1(all) | Écart-type | Exactitude | Rappel S | Rappel F | Précision F | Durée (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 0,6602 | 0,0056 | 91,49 % | 45,9 % | 29,3 % | 58,9 % | 65,00 |
| Signal ECG | Pondération | 0,4839 | 0,0042 | 67,49 % | 70,9 % | 86,1 % | 8,1 % | 19,17 |
| Signal ECG | Augmentation | 0,4649 | 0,0030 | 64,86 % | 58,6 % | 86,6 % | 6,4 % | 63,09 |
| ACP | Origine | 0,4985 | 0,0139 | 89,40 % | 7,7 % | 12,3 % | 58,1 % | 31,79 |
| ACP | Pondération | 0,4362 | 0,0066 | 60,19 % | 66,9 % | 85,8 % | 6,4 % | 37,66 |
| ACP | Augmentation | 0,4233 | 0,0046 | 60,11 % | 50,7 % | 87,4 % | 5,4 % | 50,42 |
| MiniRocket | Origine | 0,8722 | 0,0102 | 97,33 % | 62,5 % | 66,0 % | 87,2 % | 17,72 |
| MiniRocket | Pondération | 0,6979 | 0,0071 | 88,75 % | 84,9 % | 84,2 % | 23,4 % | 44,59 |
| MiniRocket | Augmentation | 0,7085 | 0,0044 | 90,99 % | 67,0 % | 84,9 % | 24,8 % | 61,71 |

### A.2 Forêt aléatoire

| Représentation | Stratégie | F1(all) | Écart-type | Exactitude | Rappel S | Rappel F | Précision F | Durée (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 0,8539 | 0,0106 | 97,16 % | 61,1 % | 50,7 % | 92,3 % | 13,68 |
| Signal ECG | Pondération | 0,8600 | 0,0034 | 97,27 % | 77,5 % | 75,2 % | 51,1 % | 7,10 |
| Signal ECG | Augmentation | 0,8098 | 0,0068 | 95,61 % | 82,7 % | 83,2 % | 36,4 % | 36,78 |
| ACP | Origine | 0,8331 | 0,0097 | 96,51 % | 55,5 % | 50,2 % | 88,5 % | 8,53 |
| ACP | Pondération | 0,8455 | 0,0061 | 96,70 % | 73,5 % | 75,2 % | 51,7 % | 3,00 |
| ACP | Augmentation | 0,7867 | 0,0050 | 94,18 % | 83,2 % | 84,6 % | 38,9 % | 23,74 |
| MiniRocket | Origine | 0,8576 | 0,0120 | 97,22 % | 60,7 % | 52,9 % | 91,9 % | 10,29 |
| MiniRocket | Pondération | 0,8721 | 0,0059 | 97,36 % | 75,6 % | 79,4 % | 59,2 % | 5,41 |
| MiniRocket | Augmentation | 0,8470 | 0,0047 | 96,44 % | 80,4 % | 82,5 % | 54,8 % | 28,91 |

### A.3 SVM RBF approché

| Représentation | Stratégie | F1(all) | Écart-type | Exactitude | Rappel S | Rappel F | Précision F | Durée (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 0,7137 | 0,0148 | 94,06 % | 42,0 % | 24,5 % | 76,2 % | 18,23 |
| Signal ECG | Pondération | 0,5692 | 0,0053 | 78,09 % | 76,0 % | 88,0 % | 11,6 % | 25,83 |
| Signal ECG | Augmentation | 0,5354 | 0,0062 | 74,49 % | 67,4 % | 87,7 % | 8,4 % | 65,57 |
| ACP | Origine | 0,7268 | 0,0038 | 94,76 % | 47,1 % | 20,7 % | 69,3 % | 24,01 |
| ACP | Pondération | 0,5995 | 0,0063 | 81,13 % | 80,1 % | 89,4 % | 11,1 % | 41,31 |
| ACP | Augmentation | 0,5616 | 0,0056 | 77,68 % | 71,6 % | 88,5 % | 8,9 % | 93,39 |
| MiniRocket | Origine | 0,8045 | 0,0185 | 95,62 % | 50,2 % | 49,3 % | 88,0 % | 18,61 |
| MiniRocket | Pondération | 0,6339 | 0,0101 | 84,17 % | 81,4 % | 89,1 % | 15,9 % | 15,91 |
| MiniRocket | Augmentation | 0,6300 | 0,0099 | 85,40 % | 67,4 % | 87,8 % | 16,0 % | 45,57 |

### A.4 XGBoost

| Représentation | Stratégie | F1(all) | Écart-type | Exactitude | Rappel S | Rappel F | Précision F | Durée (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 0,8712 | 0,0110 | 97,25 % | 63,3 % | 62,7 % | 88,5 % | 3,69 |
| Signal ECG | Pondération | 0,7587 | 0,0085 | 93,03 % | 83,8 % | 85,2 % | 28,7 % | 3,63 |
| Signal ECG | Augmentation | 0,6783 | 0,0043 | 88,92 % | 72,7 % | 85,3 % | 17,5 % | 7,33 |
| ACP | Origine | 0,8351 | 0,0122 | 96,32 % | 56,9 % | 57,6 % | 80,2 % | 1,64 |
| ACP | Pondération | 0,7177 | 0,0016 | 90,83 % | 80,1 % | 85,0 % | 26,3 % | 1,36 |
| ACP | Augmentation | 0,6313 | 0,0032 | 85,16 % | 75,2 % | 86,0 % | 15,8 % | 2,08 |
| MiniRocket | Origine | 0,8904 | 0,0096 | 97,79 % | 66,2 % | 67,9 % | 89,0 % | 3,95 |
| MiniRocket | Pondération | 0,8165 | 0,0068 | 95,36 % | 85,9 % | 86,0 % | 42,9 % | 3,10 |
| MiniRocket | Augmentation | 0,7764 | 0,0054 | 94,25 % | 76,2 % | 85,0 % | 33,4 % | 8,26 |

Les trois planches de matrices par représentation complètent les tableaux. Chaque planche compare quatre classifieurs et trois conditions d’apprentissage. Les lignes des matrices sont normalisées par classe réelle, sur les mêmes prédictions hors pli qui servent à calculer les rappels. [Matrices sur les amplitudes](../results/classical/ml_validation_confusions_samples.png) · [Matrices sur l’ACP](../results/classical/ml_validation_confusions_samples_pca.png) · [Matrices sur MiniRocket](../results/classical/ml_validation_confusions_minirocket.png)

![Matrices des douze configurations classiques sur les amplitudes ECG](../results/classical/ml_validation_confusions_samples.png)

*Figure A.1. Matrices de validation des configurations classiques sur les amplitudes.*

![Matrices des douze configurations classiques sur les composantes de l’ACP](../results/classical/ml_validation_confusions_samples_pca.png)

*Figure A.2. Matrices de validation des configurations classiques sur les composantes de l’ACP.*

![Matrices des douze configurations classiques avec MiniRocket](../results/classical/ml_validation_confusions_minirocket.png)

*Figure A.3. Matrices de validation des configurations classiques avec MiniRocket.*

### A.5 Réglages finaux et contrôle des bornes

| Modèle | Paramètre | Valeurs | Min. | Max. | Au min. | Intérieur | Au max. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Régression logistique | C | 3 | 0,1 | 10,0 | 3 | 1 | 5 |
| Forêt aléatoire | max_depth | 2 | 12 | 20 | 0 | 0 | 9 |
| Forêt aléatoire | min_samples_leaf | 2 | 2 | 5 | 9 | 0 | 0 |
| SVM RBF approché | C | 2 | 0,1 | 1,0 | 0 | 0 | 9 |
| SVM RBF approché | n_components | 2 | 128 | 256 | 0 | 0 | 9 |
| XGBoost | max_depth | 2 | 3 | 5 | 0 | 0 | 9 |
| XGBoost | learning_rate | 2 | 0,1 | 0,15 | 9 | 0 | 0 |
| XGBoost | n_estimators | 2 | 60 | 100 | 0 | 0 | 9 |

Pour la régression logistique, le réglage intérieur est obtenu avec MiniRocket sur données d’origine. La forêt aléatoire retient une profondeur de 20 et deux battements minimum par feuille. Le SVM retient une régularisation de 1,0 et 256 variables. XGBoost retient une profondeur de 5, un taux de 0,10 et 100 arbres. L’indicateur de réglage dans l’export concerne la sélection interne du pipeline final. Le classement des configurations repose sur les scores externes. [Pipeline réentraîné, paramètres et fichier associé][ml-selection]

### A.6 Métriques par classe

Chaque cellule indique **précision / rappel / F1**. La précision et le rappel sont exprimés en pourcentage. Les cinq classes ont les mêmes effectifs de référence pour toutes les configurations, soit 72 471 N, 2 223 S, 5 788 V, 641 F et 6 431 Q. [Prédictions hors pli, métriques par classe][ml-cv-class]

#### Régression logistique

| Représentation | Stratégie | N | S | V | F | Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 92,6 / 98,2 / 0,953 | 81,7 / 45,9 / 0,588 | 64,5 / 34,7 / 0,451 | 58,9 / 29,3 / 0,392 | 95,2 / 88,4 / 0,917 |
| Signal ECG | Pondération | 97,3 / 64,5 / 0,776 | 15,5 / 70,9 / 0,254 | 29,7 / 74,4 / 0,424 | 8,1 / 86,1 / 0,148 | 73,7 / 91,6 / 0,817 |
| Signal ECG | Augmentation | 96,8 / 62,9 / 0,762 | 9,3 / 58,6 / 0,160 | 34,0 / 61,5 / 0,438 | 6,4 / 86,6 / 0,119 | 79,6 / 89,9 / 0,844 |
| ACP | Origine | 90,4 / 98,2 / 0,942 | 47,5 / 7,7 / 0,133 | 58,9 / 23,9 / 0,340 | 58,1 / 12,3 / 0,203 | 91,0 / 84,5 / 0,876 |
| ACP | Pondération | 95,8 / 57,1 / 0,716 | 9,4 / 66,9 / 0,166 | 30,7 / 61,3 / 0,409 | 6,4 / 85,8 / 0,119 | 68,2 / 88,9 / 0,772 |
| ACP | Augmentation | 95,7 / 58,5 / 0,726 | 7,2 / 50,7 / 0,126 | 32,2 / 50,1 / 0,392 | 5,4 / 87,4 / 0,103 | 68,4 / 88,3 / 0,771 |
| MiniRocket | Origine | 97,7 / 99,3 / 0,985 | 88,8 / 62,5 / 0,733 | 94,3 / 89,1 / 0,917 | 87,2 / 66,0 / 0,751 | 97,9 / 97,3 / 0,976 |
| MiniRocket | Pondération | 99,2 / 87,8 / 0,931 | 25,7 / 84,9 / 0,394 | 76,6 / 92,7 / 0,839 | 23,4 / 84,2 / 0,366 | 93,4 / 98,2 / 0,958 |
| MiniRocket | Augmentation | 98,3 / 91,5 / 0,948 | 29,4 / 67,0 / 0,409 | 82,6 / 87,9 / 0,851 | 24,8 / 84,9 / 0,384 | 93,2 / 96,9 / 0,950 |

#### Forêt aléatoire

| Représentation | Stratégie | N | S | V | F | Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 97,0 / 99,8 / 0,984 | 97,8 / 61,1 / 0,752 | 97,4 / 86,2 / 0,915 | 92,3 / 50,7 / 0,655 | 99,4 / 93,8 / 0,965 |
| Signal ECG | Pondération | 98,6 / 98,4 / 0,985 | 82,2 / 77,5 / 0,798 | 93,3 / 93,5 / 0,934 | 51,1 / 75,2 / 0,608 | 98,2 / 97,0 / 0,976 |
| Signal ECG | Augmentation | 99,1 / 96,2 / 0,976 | 60,3 / 82,7 / 0,698 | 85,3 / 93,8 / 0,893 | 36,4 / 83,2 / 0,506 | 98,3 / 96,8 / 0,976 |
| ACP | Origine | 96,3 / 99,8 / 0,980 | 97,9 / 55,5 / 0,709 | 96,2 / 82,1 / 0,886 | 88,5 / 50,2 / 0,641 | 99,4 / 91,1 / 0,951 |
| ACP | Pondération | 98,4 / 98,0 / 0,982 | 79,0 / 73,5 / 0,761 | 88,7 / 91,4 / 0,900 | 51,7 / 75,2 / 0,612 | 97,7 / 96,6 / 0,972 |
| ACP | Augmentation | 99,2 / 94,5 / 0,968 | 49,2 / 83,2 / 0,619 | 77,8 / 93,4 / 0,849 | 38,9 / 84,6 / 0,532 | 96,7 / 96,4 / 0,966 |
| MiniRocket | Origine | 97,0 / 99,9 / 0,984 | 98,2 / 60,7 / 0,750 | 97,5 / 86,2 / 0,915 | 91,9 / 52,9 / 0,671 | 99,8 / 94,1 / 0,969 |
| MiniRocket | Pondération | 98,6 / 98,5 / 0,985 | 83,6 / 75,6 / 0,794 | 91,8 / 93,4 / 0,926 | 59,2 / 79,4 / 0,678 | 98,2 / 97,2 / 0,977 |
| MiniRocket | Augmentation | 99,0 / 97,2 / 0,981 | 65,6 / 80,4 / 0,722 | 85,7 / 94,2 / 0,898 | 54,8 / 82,5 / 0,659 | 98,1 / 96,9 / 0,975 |

#### SVM RBF approché

| Représentation | Stratégie | N | S | V | F | Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 94,3 / 99,2 / 0,967 | 89,6 / 42,0 / 0,572 | 85,9 / 63,1 / 0,727 | 76,2 / 24,5 / 0,371 | 98,1 / 89,1 / 0,934 |
| Signal ECG | Pondération | 98,2 / 76,2 / 0,858 | 18,9 / 76,0 / 0,303 | 48,1 / 82,0 / 0,607 | 11,6 / 88,0 / 0,205 | 80,3 / 95,5 / 0,873 |
| Signal ECG | Augmentation | 97,8 / 73,0 / 0,836 | 14,0 / 67,4 / 0,232 | 49,4 / 74,0 / 0,592 | 8,4 / 87,7 / 0,154 | 80,2 / 93,1 / 0,862 |
| ACP | Origine | 95,0 / 99,2 / 0,971 | 89,0 / 47,1 / 0,616 | 88,9 / 71,7 / 0,794 | 69,3 / 20,7 / 0,319 | 97,9 / 89,4 / 0,934 |
| ACP | Pondération | 98,5 / 79,5 / 0,880 | 22,2 / 80,1 / 0,348 | 60,1 / 84,1 / 0,701 | 11,1 / 89,4 / 0,197 | 79,5 / 96,1 / 0,870 |
| ACP | Augmentation | 98,1 / 76,5 / 0,860 | 16,7 / 71,6 / 0,270 | 58,6 / 74,9 / 0,658 | 8,9 / 88,5 / 0,161 | 79,0 / 94,1 / 0,859 |
| MiniRocket | Origine | 96,0 / 99,2 / 0,976 | 86,9 / 50,2 / 0,637 | 89,8 / 76,7 / 0,828 | 88,0 / 49,3 / 0,632 | 97,7 / 93,0 / 0,953 |
| MiniRocket | Pondération | 98,9 / 82,8 / 0,901 | 23,6 / 81,4 / 0,366 | 60,8 / 88,6 / 0,721 | 15,9 / 89,1 / 0,270 | 86,0 / 96,3 / 0,908 |
| MiniRocket | Augmentation | 98,3 / 85,4 / 0,914 | 22,0 / 67,4 / 0,332 | 64,1 / 81,7 / 0,718 | 16,0 / 87,8 / 0,270 | 88,7 / 94,4 / 0,914 |

#### XGBoost

| Représentation | Stratégie | N | S | V | F | Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Signal ECG | Origine | 97,4 / 99,6 / 0,985 | 94,4 / 63,3 / 0,758 | 95,6 / 87,5 / 0,914 | 88,5 / 62,7 / 0,734 | 98,7 / 94,6 / 0,966 |
| Signal ECG | Pondération | 99,0 / 93,0 / 0,959 | 45,6 / 83,8 / 0,591 | 81,8 / 93,3 / 0,872 | 28,7 / 85,2 / 0,430 | 91,0 / 97,4 / 0,941 |
| Signal ECG | Augmentation | 98,2 / 89,0 / 0,934 | 31,4 / 72,7 / 0,439 | 73,9 / 87,5 / 0,802 | 17,5 / 85,3 / 0,291 | 90,2 / 95,1 / 0,926 |
| ACP | Origine | 96,5 / 99,5 / 0,980 | 94,0 / 56,9 / 0,709 | 93,8 / 80,1 / 0,864 | 80,2 / 57,6 / 0,670 | 98,2 / 92,8 / 0,954 |
| ACP | Pondération | 98,7 / 90,8 / 0,946 | 36,0 / 80,1 / 0,497 | 75,7 / 89,5 / 0,820 | 26,3 / 85,0 / 0,402 | 88,4 / 96,5 / 0,923 |
| ACP | Augmentation | 98,6 / 84,9 / 0,912 | 23,4 / 75,2 / 0,356 | 64,4 / 83,4 / 0,727 | 15,8 / 86,0 / 0,266 | 85,8 / 93,5 / 0,895 |
| MiniRocket | Origine | 97,9 / 99,7 / 0,988 | 95,2 / 66,2 / 0,781 | 96,6 / 90,9 / 0,937 | 89,0 / 67,9 / 0,770 | 99,2 / 96,5 / 0,978 |
| MiniRocket | Pondération | 99,2 / 95,5 / 0,973 | 54,2 / 85,9 / 0,664 | 85,6 / 95,1 / 0,901 | 42,9 / 86,0 / 0,572 | 96,3 / 97,9 / 0,971 |
| MiniRocket | Augmentation | 98,7 / 94,9 / 0,968 | 50,0 / 76,2 / 0,604 | 82,6 / 91,7 / 0,869 | 33,4 / 85,0 / 0,480 | 96,3 / 95,8 / 0,961 |

## Annexe B. Mesures de calcul et parallélisme

Les mesures de cette annexe proviennent du journal expérimental du benchmark classique, conservé dans une version antérieure du notebook 03. [Archive du pilote classique][ml-compute]

### B.1 Pilote de parallélisme

Le pilote compare neuf réglages sur le même échantillon stratifié de 1 000 battements, avec augmentation et cinq plis externes. Le protocole utilise un réglage par classifieur pour cette mesure et conserve les trois représentations. Le temps de référence pour un pli augmenté, exécuté seul avec six threads, est de 22,74 s. À six threads par pli, trois plis traités en parallèle donnent 45,44 s pour les cinq plis, soit une accélération d’environ 2,50 si les coûts des plis isolés sont comparables. Sur le jeu complet, les essais concurrents avec cinq puis trois plis ont été interrompus par des violations d’accès, d’où le passage à un pli à la fois. [Pilote, référence séquentielle et décision][ml-compute]

| Plis en parallèle | Threads par pli | Durée (s) | CPU moyen (%) | GPU moyen (%) | Pic RAM Python (Gio) | RAM libre min. (Gio) |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 4 | 43,94 | 20,92 | 36,66 | 0,62 | 11,01 |
| 5 | 2 | 44,48 | 17,05 | 35,50 | 0,68 | 11,06 |
| 3 | 6 | 45,44 | 24,70 | 37,12 | 0,63 | 11,05 |
| 4 | 4 | 46,97 | 20,48 | 36,44 | 0,64 | 11,03 |
| 2 | 8 | 51,15 | 23,67 | 33,84 | 0,59 | 11,08 |
| 5 | 4 | 52,26 | 23,41 | 31,47 | 0,69 | 11,03 |
| 5 | 6 | 56,98 | 25,46 | 29,58 | 0,70 | 10,57 |
| 4 | 6 | 57,70 | 24,27 | 32,99 | 0,65 | 11,07 |
| 5 | 8 | 59,61 | 27,41 | 30,40 | 0,70 | 10,34 |

### B.2 Mesures sur les données d’origine

Le second pilote distingue le coût de la préparation des données et des représentations du coût de l’ajustement et de la prédiction. Sur un essai déjà représenté, la régression logistique et le SVM demandent de 0,02 à 0,07 s, la forêt aléatoire de 0,13 à 0,20 s et XGBoost de 0,34 à 0,38 s. Le pic de mémoire est de 0,62 Gio à l’arrondi près et inclut les objets déjà chargés par Python. Certaines mesures GPU manquent car l’intervalle entre relevés est de 200 ms, parfois plus long que l’essai. Un relevé GPU décrit l’activité de la carte entière. [Chronométrage sur le pilote][ml-compute]

| Représentation | Modèle | Durée (s) | CPU (%) | GPU (%) | Pic RAM (Gio) |
| --- | --- | --- | --- | --- | --- |
| Signal ECG | Régression logistique | 0,07 | 9,95 | — | 0,62 |
| Signal ECG | Forêt aléatoire | 0,16 | 7,27 | 17,0 | 0,62 |
| Signal ECG | SVM RBF approché | 0,02 | 4,25 | — | 0,62 |
| Signal ECG | XGBoost | 0,38 | 15,83 | 8,5 | 0,62 |
| ACP | Régression logistique | 0,05 | 6,22 | 0,0 | 0,62 |
| ACP | Forêt aléatoire | 0,13 | 9,86 | — | 0,62 |
| ACP | SVM RBF approché | 0,02 | 4,60 | — | 0,62 |
| ACP | XGBoost | 0,34 | 16,01 | 0,0 | 0,62 |
| MiniRocket | Régression logistique | 0,05 | 13,82 | — | 0,62 |
| MiniRocket | Forêt aléatoire | 0,20 | 14,93 | 4,0 | 0,62 |
| MiniRocket | SVM RBF approché | 0,03 | 6,12 | — | 0,62 |
| MiniRocket | XGBoost | 0,38 | 16,29 | 4,0 | 0,62 |

Ces durées sur échantillon éclairent la charge de chaque opération. Sur le jeu complet, les coûts relatifs changent. Avec MiniRocket sur données d’origine, le réajustement externe demande en moyenne 3,95 s pour XGBoost et 17,72 s pour la régression logistique, hors calcul partagé de la représentation et recherche interne. [Temps moyens des réajustements][ml-cv]

### B.3 Extrapolation et mesures observées

L’estimation extrapole l’ajustement selon l’effectif d’apprentissage après préparation, et la prédiction selon l’effectif de validation. La préparation commune ajoute le coût des stratégies et des représentations partagées. Le tableau considère le réglage à un seul pli à la fois. Les coûts de la sélection et de l’ajustement finaux des 36 modèles s’ajoutent au temps de validation estimé. [Hypothèses et résultats de l’extrapolation][ml-compute]

| Stratégie | Configurations | Battements après préparation | Préparation (min/pli) | Estimation (min/pli) | Estimation sur cinq plis (h) |
| --- | --- | --- | --- | --- | --- |
| Données d’origine | 12 | 87 554 | 0,23 | 28,30 | 2,36 |
| Pondération | 12 | 87 554 | 0,24 | 28,30 | 2,36 |
| Augmentation | 12 | 362 355 | 0,97 | 114,18 | 9,51 |
| Total | 36 | — | 1,45 | 170,78 | 14,23 |

Le total de 14,23 h est une estimation à partir d’un pilote, sensible au matériel, à la taille des données et à la durée des opérations extrapolées. Les 3 h 24 min mentionnées en section 7 correspondent aux seules évaluations encore à calculer lors de la reprise du benchmark. [Mesures de reprise][ml-compute]

## Annexe C. Résultats par classe des CNN et des modèles finaux

### C.1 Validation externe du CNN 1D

Les cellules du tableau indiquent **précision / rappel / F1**. La précision et le rappel sont exprimés en pourcentage. Les effectifs correspondent aux battements d’entraînement qui ont reçu une prédiction hors pli. [Résultats CNN 1D par classe][cnn1-cv-class] · [Matrice des six configurations](../results/cnn_1d/cnn_1d_validation_confusions.png)

![Matrices en validation pour les deux CNN 1D sous trois stratégies](../results/cnn_1d/cnn_1d_validation_confusions.png)

*Figure C.1. Comparaison des erreurs des CNN 1D par architecture et condition d’apprentissage, avec réglage au F1 macro.*

#### CNN 1D compact

| Classe | Effectif | Origine | Pondération | Augmentation |
| --- | --- | --- | --- | --- |
| N | 72 471 | 97,4 / 99,2 / 0,983 | 98,9 / 67,5 / 0,802 | 98,3 / 91,9 / 0,950 |
| S | 2 223 | 85,4 / 51,5 / 0,643 | 9,9 / 82,3 / 0,176 | 29,5 / 68,2 / 0,412 |
| V | 5 788 | 92,7 / 89,5 / 0,911 | 73,4 / 87,6 / 0,799 | 88,2 / 85,9 / 0,870 |
| F | 641 | 83,0 / 56,3 / 0,671 | 15,0 / 83,3 / 0,254 | 23,2 / 85,0 / 0,365 |
| Q | 6 431 | 96,8 / 96,4 / 0,966 | 69,5 / 97,9 / 0,813 | 93,9 / 97,1 / 0,954 |

#### CNN 1D résiduel

| Classe | Effectif | Origine | Pondération | Augmentation |
| --- | --- | --- | --- | --- |
| N | 72 471 | 99,1 / 99,4 / 0,993 | 99,4 / 93,1 / 0,961 | 99,3 / 98,3 / 0,988 |
| S | 2 223 | 89,0 / 83,5 / 0,862 | 40,8 / 90,3 / 0,562 | 70,3 / 87,6 / 0,780 |
| V | 5 788 | 96,0 / 96,5 / 0,963 | 87,3 / 93,8 / 0,904 | 95,2 / 95,6 / 0,954 |
| F | 641 | 85,9 / 76,3 / 0,808 | 29,5 / 89,1 / 0,443 | 75,0 / 84,4 / 0,794 |
| Q | 6 431 | 99,4 / 98,6 / 0,990 | 95,8 / 98,5 / 0,971 | 97,9 / 99,2 / 0,986 |

### C.2 Validation externe du CNN 2D

Les cellules indiquent **précision / rappel / F1**. La précision et le rappel sont exprimés en pourcentage. Les scores du ResNet-18 sont calculés sur les prédictions hors pli regroupées, comme ceux du compact. [Scores du compact par classe][cnn2-cv-class] · [Validation du ResNet-18][nb05]

| Classe | Effectif | Compact d’origine · F1(all) | Compact augmenté · F1(all) | ResNet-18 d’origine · F2(S,F) | ResNet-18 augmenté · F2(S,F) |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 72 471 | 96,7 / 99,1 / 0,979 | 98,6 / 86,0 / 0,919 | 99,0 / 99,4 / 0,992 | 99,5 / 98,9 / 0,992 |
| S | 2 223 | 78,3 / 51,3 / 0,620 | 19,0 / 67,9 / 0,297 | 89,4 / 83,1 / 0,861 | 81,2 / 90,6 / 0,856 |
| V | 5 788 | 89,1 / 86,6 / 0,878 | 80,5 / 83,5 / 0,820 | 96,8 / 94,4 / 0,956 | 95,0 / 96,9 / 0,960 |
| F | 641 | 87,6 / 30,7 / 0,455 | 16,6 / 87,8 / 0,279 | 83,9 / 77,8 / 0,807 | 77,7 / 86,4 / 0,818 |
| Q | 6 431 | 98,4 / 92,2 / 0,952 | 92,3 / 96,5 / 0,943 | 98,1 / 98,8 / 0,984 | 98,7 / 99,2 / 0,990 |

![Matrices de confusion du CNN 2D compact et du ResNet-18 sur données d’origine et avec augmentation](figures/cnn_2d_validation_confusions.png)

*Figure C.2. Confusions hors pli du benchmark réglé au F1(all).* Le compact est sur la première ligne et le ResNet-18 sur la seconde. La colonne de gauche présente les données d’origine et celle de droite l’augmentation. [Matrices de validation du notebook 05][nb05]

### C.3 Tests des références de chaque famille

Au test, XGBoost avec MiniRocket entraîné sur données d’origine atteint **0,8759 de F1 macro** et **97,69 % d’exactitude**. Parmi les 556 battements S, 209 sont prédits N. Parmi les 162 F, 42 sont prédits N et 14 sont prédits V. Le rappel atteint 60,4 % pour S et 65,4 % pour F, avec des précisions de 93,9 % et 85,5 %. Le test confirme que ces deux classes restent les plus difficiles pour la référence classique. [Scores globaux et détaillés au test][test1] · [Rapport par classe][class-ml] · [Matrice classique au test](../results/classical/ml_test_confusion.png)

Au test, le CNN 1D résiduel d’origine, retenu au F1(all), obtient **0,901 au F1(all)** et **0,726 au F2(S,F)**. Le résiduel augmenté, retenu au F2(S,F), atteint respectivement **0,908** et **0,794**. Son rappel de S passe de 66,9 à 84,5 % et celui de F de 71,0 à 73,5 %. Les fausses alertes S ou F passent de 0,6 à 6,5 pour 1 000 N. [Évaluation au test des CNN 1D][nb04] · [Prédictions des deux références][test1-predictions]

Le notebook 05 compare deux références sur le test. Le ResNet-18 d’origine réglé au F1(all), réajusté pendant **7 époques**, atteint **0,912 au F1(all)** et **0,786 au F2(S,F)**. Le ResNet-18 augmenté réglé au F2(S,F), réajusté pendant **16 époques**, atteint respectivement **0,915** et **0,843**. Son rappel de F atteint 86,4 %, contre 75,9 % pour cette référence sur données d’origine. La comparaison finale emploie, pour les données d’origine, le fichier issu du réglage au F2(S,F). [Évaluation au test des CNN 2D][nb05] · [Réajustements du notebook 05][resnet18-model-selection]

Le fichier du compact 2D évalué au test dans le protocole initial a été réajusté pendant 30 époques, avec un F2(S,F) de réglage interne de 0,513. [Compact évalué au test][cnn2-f2-selection]

| Classe | Effectif | XGBoost avec MiniRocket | CNN 1D résiduel | ResNet-18 d’origine |
| --- | --- | --- | --- | --- |
| N | 18 118 | 97,8 / 99,7 / 0,988 | 98,6 / 99,6 / 0,991 | 98,8 / 99,5 / 0,992 |
| S | 556 | 93,9 / 60,4 / 0,735 | 98,2 / 66,9 / 0,796 | 89,6 / 77,5 / 0,831 |
| V | 1 448 | 95,9 / 91,4 / 0,936 | 93,9 / 96,5 / 0,952 | 96,7 / 94,0 / 0,953 |
| F | 162 | 85,5 / 65,4 / 0,741 | 87,1 / 71,0 / 0,782 | 84,2 / 75,9 / 0,799 |
| Q | 1 608 | 99,5 / 96,3 / 0,979 | 98,5 / 98,4 / 0,984 | 98,6 / 98,6 / 0,986 |

*Les cellules indiquent précision / rappel / F1. La précision et le rappel sont exprimés en pourcentage.* [Prédictions de test][test2-predictions]

![Matrice de confusion de XGBoost avec MiniRocket sur le test commun](../results/classical/ml_test_confusion.png)

*Figure C.3. Confusions de la référence classique au test. La comparaison commune figure en section 6.*

### C.4 Jeu de test des cinq finalistes au F3(S,F)

| Configuration | F1(all) | F2(S,F) |
| --- | ---: | ---: |
| ResNet-18 augmenté | 0,915 | 0,843 |
| CNN 1D résiduel augmenté | 0,908 | 0,794 |
| XGBoost MiniRocket pondéré | 0,806 | 0,721 |
| Forêt MiniRocket augmentée | 0,845 | 0,745 |
| ResNet-18 d’origine | 0,881 | 0,663 |

*Tableau C.5. Scores complémentaires sur le test commun, dans l’ordre du classement au F3(S,F).* [Prédictions des finalistes][test-finalistes]

| Classe | Effectif | ResNet-18 augmenté | CNN 1D résiduel augmenté | XGBoost pondéré | Forêt augmentée | ResNet-18 d’origine |
| --- | ---: | --- | --- | --- | --- | --- |
| N | 18 118 | 99,4 / 99,0 / 0,992 | 99,2 / 99,1 / 0,991 | 99,2 / 95,4 / 0,972 | 98,9 / 97,5 / 0,982 | 98,6 / 99,6 / 0,991 |
| S | 556 | 82,1 / 85,6 / 0,838 | 78,3 / 84,5 / 0,813 | 49,4 / 82,7 / 0,619 | 64,9 / 75,5 / 0,698 | 95,3 / 72,8 / 0,826 |
| V | 1 448 | 93,8 / 96,6 / 0,952 | 94,9 / 96,0 / 0,955 | 86,8 / 94,4 / 0,905 | 87,1 / 93,6 / 0,902 | 93,8 / 95,6 / 0,947 |
| F | 162 | 74,5 / 86,4 / 0,800 | 85,6 / 73,5 / 0,791 | 41,9 / 86,4 / 0,565 | 55,6 / 83,3 / 0,667 | 91,2 / 51,2 / 0,656 |
| Q | 1 608 | 99,6 / 98,8 / 0,992 | 99,6 / 98,6 / 0,991 | 96,6 / 97,6 / 0,971 | 98,4 / 96,7 / 0,976 | 99,2 / 97,9 / 0,986 |

*Les cellules indiquent précision / rappel / F1. La précision et le rappel sont exprimés en pourcentage. Les deux modèles classiques utilisent MiniRocket. Les colonnes suivent le classement au test du tableau 14.* [Prédictions des finalistes][test-finalistes]

## Annexe D. Descripteurs des données augmentées

Le tableau reprend les premier quartile, médiane et troisième quartile sur les battements d’origine et sur les variantes. Pour les deux descripteurs, seuls les échantillons de la longueur effective estimée entrent dans le calcul. Le détail complète la figure 15 et permet de distinguer le déplacement de la médiane de celui des quartiles. [Comparaison des descripteurs du notebook 02][nb02]

| Classe | Descripteur | Origine · Q1 / médiane / Q3 | Variantes · Q1 / médiane / Q3 |
| --- | --- | --- | --- |
| S | Amplitude moyenne | 0,2730 / 0,3344 / 0,3740 | 0,2692 / 0,3342 / 0,3746 |
| S | Variation absolue moyenne | 0,0332 / 0,0422 / 0,0475 | 0,0263 / 0,0338 / 0,0435 |
| V | Amplitude moyenne | 0,2729 / 0,3342 / 0,5449 | 0,2724 / 0,3344 / 0,5457 |
| V | Variation absolue moyenne | 0,0228 / 0,0271 / 0,0326 | 0,0198 / 0,0250 / 0,0309 |
| F | Amplitude moyenne | 0,2203 / 0,2424 / 0,2650 | 0,2204 / 0,2425 / 0,2653 |
| F | Variation absolue moyenne | 0,0371 / 0,0405 / 0,0443 | 0,0335 / 0,0381 / 0,0430 |
| Q | Amplitude moyenne | 0,2695 / 0,4162 / 0,5178 | 0,2697 / 0,4176 / 0,5182 |
| Q | Variation absolue moyenne | 0,0320 / 0,0341 / 0,0362 | 0,0282 / 0,0313 / 0,0339 |

## Annexe E. Correspondance avec les notebooks et les résultats

| Notebook | Contenu exploité dans le rapport | Sorties de référence |
| --- | --- | --- |
| [01 · Exploration][nb01] | Base MIT-BIH et format de l’export, extraction, intégrité, classes, profils et descripteurs | Figures 1 à 12 et tableaux 1 à 4 |
| [02 · Augmentation][nb02] | Alternatives, choix du rééchantillonnage, quotas et donneurs, contrôles et utilisation dans les plis | Figures 13 à 15, tableau 5, annexe D |
| [03 · Machine learning][nb03] | MiniRocket et ACP, classifieurs, validation imbriquée, benchmark, sensibilité à $\beta$ et contrôle du réglage au F2 moyen sur S et F | [Synthèse des configurations][ml-cv], [sélection][ml-selection], [scores au F2 moyen sur S et F][ml-f2], annexes A et B |
| [04 · CNN 1D][nb04] | Architectures, sensibilité à $\beta$ sur quatre configurations, réglage au F2(S,F) des résiduels et test | [Benchmark 1D][cnn1-cv], [validation au F2(S,F)][cnn1-f2], [fichiers sauvegardés][cnn1-selection] |
| [05 · CNN 2D][nb05] | CWT, sensibilité à $\beta$ sur quatre configurations, réglage, sauvegarde et test des ResNet-18 | [Synthèse 2D][resnet18-summary], [pertes par époque][resnet18-losses], [fichiers sauvegardés][resnet18-model-selection], [test][test2-predictions] |
| [06 · Comparaison finale][nb06] | Classement initial, reclassement au F2(S,F), réglage ciblé, sensibilité à $\beta$ et comparaison des cinq finalistes au F3(S,F) sur le test | Tableaux 12 à 14, figures 25 et 26, [prédictions finales][test-finalistes] |
| [07 · Interprétabilité][nb07] | Cartes Grad-CAM pour les cinq classes, vérification par masquage, analyse des erreurs S et F et perturbation du remplissage | Section 6.3, figures 27 à 30, tableaux 15 à 18 |

Les modèles sauvegardés sont conservés dans `models/f1_macro/` et `models/f2_s_f/`. L’archive finale associe chaque configuration à son fichier et permet de reconstruire les matrices de la figure 26. [Organisation du dépôt](../README.md) · [Prédictions des finalistes][test-finalistes]

[mitdb]: https://physionet.org/content/mitdb/1.0.0/
[kaggle]: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
[kachuee]: https://arxiv.org/abs/1805.00794
[kachuee-data]: https://arxiv.org/html/1805.00794#S2
[kachuee-prep]: https://arxiv.org/html/1805.00794#S3.SS1
[kachuee-model]: https://arxiv.org/html/1805.00794#S3.SS2
[kachuee-test]: https://arxiv.org/html/1805.00794#S4.SS1
[minirocket]: https://arxiv.org/abs/2012.08791
[xgboost]: https://arxiv.org/abs/1603.02754
[smote]: https://doi.org/10.1613/jair.953
[wang]: https://www.mdpi.com/1099-4300/23/1/119
[he]: ../references/articles/2016-he-deep-residual-learning.pdf
[xie]: ../references/articles/2024-xie-resnet-scalogram-ecg.pdf
[mishra]: ../references/articles/2026-mishra-wsrnet-ecg.pdf
[mishra-fig]: ../references/articles/2026-mishra-wsrnet-ecg.pdf#page=2
[zaky]: ../references/articles/2026-zaky-se-resnet-ecg.pdf
[li]: ../references/articles/2026-li-transecg-net.pdf
[gradcam]: https://arxiv.org/abs/1610.02391
[interpatient]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7570975/
[nested]: https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
[leakage]: https://imbalanced-learn.org/stable/common_pitfalls.html
[cwt]: https://pywavelets.readthedocs.io/en/stable/ref/cwt.html
[nb01]: ../notebooks/01_EDA.ipynb
[nb02]: ../notebooks/02_Preprocessing.ipynb
[nb03]: ../notebooks/03_Machine_Learning.ipynb
[nb04]: ../notebooks/04_CNN_1D.ipynb
[nb05]: ../notebooks/05_CNN_2D.ipynb
[nb06]: ../notebooks/06_Final_Comparison.ipynb
[nb07]: ../notebooks/07_Interpretability.ipynb
[preprocessing-code]: ../scripts/preprocessing.py
[features-code]: ../scripts/features.py
[models-code]: ../scripts/models.py
[cnn-code]: ../scripts/cnn.py
[cnn2-code]: ../scripts/cnn_2d.py
[ml-cv]: ../results/classical/ml_benchmark_summary.csv
[ml-cv-class]: ../results/classical/ml_validation_per_class.csv
[ml-folds]: ../results/classical/ml_benchmark_folds.csv
[ml-selection]: ../results/classical/ml_model_selection.csv
[ml-f2]: ../results/classical/f2_classical_validation.csv
[ml-f2-folds]: ../results/classical/f2_classical_folds.csv
[ml-compute]: https://github.com/jean2206/heartbeat-classification/blob/6b9c4d66db35952d6427774c563a8d3c59083e65/notebooks/03_Machine_Learning.ipynb
[cnn1-cv]: ../results/cnn_1d/cnn_1d_benchmark_summary.csv
[cnn1-cv-class]: ../results/cnn_1d/cnn_1d_validation_per_class.csv
[cnn1-folds]: ../results/cnn_1d/cnn_1d_benchmark_folds.csv
[cnn1-selection]: ../results/cnn_1d/cnn_1d_model_selection.csv
[cnn1-selection-scores]: ../results/cnn_1d/cnn_1d_validation_selection.csv
[cnn1-test]: ../results/cnn_1d/cnn_1d_test_summary.csv
[cnn1-f2]: ../results/cnn_1d/f2_cnn_1d_validation.csv
[cnn1-f2-tuning]: ../results/cnn_1d/f2_cnn_1d_tuning.csv
[cnn2-cv]: ../results/cnn_2d/cnn_2d_benchmark_summary.csv
[cnn2-cv-class]: ../results/cnn_2d/cnn_2d_validation_per_class.csv
[cnn2-selection]: ../results/cnn_2d/cnn_2d_model_selection.csv
[cnn2-f2-selection]: ../results/cnn_2d/f2_cnn_2d_model_selection.csv
[cnn-paired]: ../results/comparison/cnn_2d_vs_1d_strategies_validation.csv
[resnet18-summary]: ../results/cnn_2d/resnet18_validation_summary.csv
[resnet18-folds]: ../results/cnn_2d/resnet18_validation_folds.csv
[resnet18-predictions]: ../results/cnn_2d/resnet18_validation_predictions.npz
[resnet18-loss-replay]: ../scripts/resnet18_losses.py
[resnet18-losses]: ../results/cnn_2d/resnet18_validation_losses.csv
[resnet18-refit]: ../scripts/resnet18_final.py
[resnet18-model-selection]: ../results/cnn_2d/resnet18_model_selection.csv
[test1]: ../results/comparison/cnn_1d_vs_classical_test.csv
[test1-predictions]: ../results/comparison/cnn_1d_vs_classical_test_predictions.npz
[test2-predictions]: ../results/comparison/resnet18_vs_1d_classical_test_predictions.npz
[test-finalistes]: ../results/comparison/f3_finalists_test_predictions.npz
[test-baseline]: ../results/comparison/logistic_baseline_test_predictions.npz
[streamlit-demo]: ../streamlit/README.md#lancement-local
[test-compact-predictions]: ../results/comparison/cnn_2d_vs_1d_classical_test_predictions.npz
[f2-comparaison]: ../results/comparison/f2_comparison.csv
[f2-final]: ../results/comparison/f2_final_selection.csv
[class-ml]: ../results/classical/ml_test_per_class.csv
[class-1d]: ../results/cnn_1d/cnn_1d_test_per_class.csv
[class-2d]: ../results/cnn_2d/cnn_2d_test_per_class.csv
