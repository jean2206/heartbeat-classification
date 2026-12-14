"""Vues pédagogiques à partir des résultats du projet."""

from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from donnees import (
    CLASSES, MEAN_F3, REPO, ROOT, SCORE_COLUMNS, beats, benchmark, count, decimal, finalist_validation_predictions,
    model_label, name, pct, ranked_table, test_finalists, validation_finalists, validation_predictions,
)
from scripts.fbeta_analysis import fbeta_curves, mean_fbeta
from scripts.preprocessing import CLASS_CODES, SAMPLING_RATE_HZ, effective_signal_lengths
from scripts.preprocessing_figures import sample_window
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


TEAL = "#6edbc3"
RUST = "#ffa58b"
CHART_TEXT = "#e8f0f3"
CHART_BACKGROUND = "#17232e"
CHART_GRID = "#344754"
COLORS = (TEAL, "#9cb6ff", RUST, "#dcb1f3", "#f0ce7d")
TIME_MS = 1000 * np.arange(187) / SAMPLING_RATE_HZ
NOTEBOOKS = {
    1: "01_EDA", 2: "02_Preprocessing", 3: "03_Machine_Learning",
    4: "04_CNN_1D", 5: "05_CNN_2D", 6: "06_Final_Comparison", 7: "07_Interpretability",
}


def sources(*numbers):
    links = [f"[Notebook {number:02}]({REPO}/blob/main/notebooks/{NOTEBOOKS[number]}.ipynb)" for number in numbers]
    st.caption(" · ".join(links))


def heading(context, title, lead):
    st.markdown(f'<p class="eyebrow">{context}</p>', unsafe_allow_html=True)
    st.header(title)
    st.markdown(lead)


def reperes(*items):
    cards = "".join(
        f'<div class="oral-note"><strong>{escape(title)}</strong><p>{escape(body)}</p></div>'
        for title, body in items
    )
    st.markdown(f'<div class="oral-notes">{cards}</div>', unsafe_allow_html=True)


def chart(figure, *, height=320, key):
    figure.update_layout(
        template="plotly_dark", height=height, margin=dict(l=12, r=16, t=14, b=14),
        font=dict(color=CHART_TEXT, size=13), paper_bgcolor=CHART_BACKGROUND,
        plot_bgcolor=CHART_BACKGROUND, colorway=COLORS,
        legend=dict(orientation="h", y=-0.22, x=0),
        xaxis=dict(gridcolor=CHART_GRID, zeroline=False), yaxis=dict(gridcolor=CHART_GRID),
    )
    st.plotly_chart(figure, key=key, width="stretch", theme=None,
                    config={"displaylogo": False, "scrollZoom": False})


def confusion_chart(labels, predictions, *, normalized, key, height=315):
    matrix = confusion_matrix(labels, predictions, labels=list(CLASS_CODES),
                              normalize="true" if normalized else None)
    annotations = [[pct(value) if normalized else count(value) for value in line] for line in matrix]
    figure = go.Figure(go.Heatmap(
        z=matrix, x=list(CLASS_CODES.values()), y=list(CLASS_CODES.values()), text=annotations,
        texttemplate="%{text}", textfont=dict(color=CHART_TEXT),
        colorscale=[[0, "#192839"], [0.5, "#21485c"], [1, "#246e84"]],
        zmin=0, zmax=1 if normalized else None,
        hovertemplate="Réelle %{y} · prédite %{x}<br>%{text}<extra></extra>",
        colorbar=dict(tickformat=".0%" if normalized else "d"),
    ))
    figure.update_xaxes(title_text="Classe prédite")
    figure.update_yaxes(title_text="Classe réelle", autorange="reversed")
    chart(figure, height=height, key=key)


def compare_confusion_charts(labels, predictions, names, *, family, stage, defaults=(0, 1)):
    st.subheader("Matrices de confusion")
    st.caption(
        ("Battements du test." if stage == "Test" else "Prédictions hors pli regroupées en validation externe.")
        + " Les lignes donnent les classes réelles et les colonnes les classes prédites. En pourcentage, la diagonale donne le rappel."
    )
    normalized = st.toggle("Pourcentage par classe réelle", value=True, key=f"matrice-normalisée-{family}")
    if family == "classical":
        sides = ["Matrice 1 · Classifieur, représentation et stratégie de rééquilibrage",
                 "Matrice 2 · Classifieur, représentation et stratégie de rééquilibrage"]
    elif family in ("selection", "test"):
        sides = ["Matrice 1 · Finaliste", "Matrice 2 · Finaliste"]
    else:
        sides = ["Configuration à gauche", "Configuration à droite"]
    for column, default, side in zip(st.columns(2, gap="large"), defaults, sides, strict=True):
        with column:
            index = st.selectbox(side, list(range(len(names))), index=default,
                                 format_func=names.__getitem__, key=f"matrice-{family}-{stage}-{side}")
            confusion_chart(labels, predictions[index], normalized=normalized, key=f"comparaison-{family}-{stage}-{side}")


def signal_figure(signal, *, variant=None, show_padding=True):
    figure = go.Figure(go.Scatter(x=TIME_MS, y=signal, name="ECG d’origine", line=dict(color=TEAL, width=2.6)))
    if variant is not None:
        figure.add_scatter(x=TIME_MS, y=variant, name="Variante", line=dict(color=RUST, width=2, dash="dash"))
    length = int(effective_signal_lengths(signal[None])[0])
    if show_padding and 0 < length < len(signal):
        figure.add_vrect(x0=TIME_MS[length-1], x1=TIME_MS[-1], fillcolor="#7ca0bd", opacity=.17,
                        layer="below", line_width=0, annotation_text="Zéros terminaux", annotation_position="top right")
    figure.update_xaxes(title_text="Temps dans le segment (ms)")
    figure.update_yaxes(title_text="Amplitude normalisée")
    return figure


def introduction():
    left, right = st.columns([1, 1.15], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="hero"><p class="eyebrow">Projet de fin de formation en data science</p>'
            '<h1>Anomalies cardiaques et ECG</h1>'
            '<p class="hero-lead">Classer des pathologies cardiaques à partir d’enregistrements ECG.</p>'
            '<p class="hero-credit">Jean Bulté · DataScientest / Liora · Cohorte mars26</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        time, signal = sample_window(360)
        visible = time < 4
        figure = go.Figure(go.Scatter(x=time[visible], y=signal[visible], line=dict(color=TEAL, width=2.6)))
        figure.update_xaxes(title_text="Temps (s)", range=[0, 4])
        figure.update_yaxes(title_text="Amplitude relative", range=[-.18, 1.6])
        chart(figure, height=235, key="ecg-ouverture")
        st.caption("Tracé ECG schématique de l’activité électrique du cœur au cours du temps.")
    st.subheader("Objectif du projet")
    st.markdown(
        "Comparer les modèles sur leur capacité à **repérer les anomalies cardiaques**, "
        "y compris les moins fréquentes, tout en limitant les fausses alertes."
    )
    st.subheader("Plan de la soutenance")
    steps = (
        ("Données et protocole", "Explorer les données, rééquilibrer les classes et définir l’évaluation."),
        ("Modèles", "Comparer le machine learning classique et les CNN 1D et 2D."),
        ("Sélection et test", "Choisir un modèle en validation, puis mesurer ses performances sur le test commun."),
        ("Interprétabilité et démo", "Examiner les erreurs, rejouer une prédiction et conclure sur les limites."),
    )
    items = "".join(
        f'<li class="oral-note"><strong><span class="plan-index" aria-hidden="true">{number}</span>'
        f'{escape(title)}</strong><p>{escape(body)}</p></li>'
        for number, (title, body) in enumerate(steps, start=1)
    )
    st.markdown(f'<ol class="presentation-plan" role="list">{items}</ol>', unsafe_allow_html=True)


def donnees_ecg():
    heading("01 · Exploration", "Du signal ECG aux battements annotés",
            "La base d’origine fournit des enregistrements continus. Le projet utilise un export de battements déjà segmentés.")
    view = st.segmented_control(
        "Lecture des données", ["ECG et base MIT-BIH", "Effectifs et contrôles"],
        default="ECG et base MIT-BIH", selection_mode="single", key="vue-donnees",
    )
    if view == "Effectifs et contrôles":
        effectifs_et_controles()
    else:
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            st.subheader("Lire un battement ECG")
            st.markdown("Un ECG représente les variations du potentiel électrique mesurées à la surface du corps au cours du temps.")
            st.image(str(ROOT / "visualizations/eda/composantes_ecg.png"), width="stretch")
            st.caption("Schéma d’un battement type. Les lettres des ondes et celles des classes désignent des objets différents. "
                       "[Repères ECG, Manuel MSD](https://www.msdmanuals.com/professional/multimedia/image/electrocardiography-ecg-waves)")
        with right:
            st.subheader("Base MIT-BIH d’origine")
            st.markdown(
                "- **47 sujets**, **48 enregistrements ambulatoires** d’environ 30 minutes.\n"
                "- **Deux canaux ECG**, numérisés à **360 Hz**.\n"
                "- **Annotations de référence** des battements, relues par des cardiologues."
            )
            st.caption("[MIT-BIH Arrhythmia Database, PhysioNet](https://physionet.org/content/mitdb/1.0.0/)")
            st.subheader("Export utilisé dans le projet")
            st.markdown("Les CSV contiennent des **battements segmentés à 125 Hz**. Chaque ligne associe "
                        "**187 amplitudes normalisées**, avec éventuellement des zéros terminaux, à l’une des cinq classes **N, S, V, F, Q**.")
            st.caption("[Export ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)")
        reperes(
            ("Onde P", "Dépolarisation des oreillettes."),
            ("Complexe QRS", "Dépolarisation des ventricules. Le pic R est un repère de position du battement."),
            ("Onde T", "Repolarisation des ventricules."),
        )
    sources(1)


def effectifs_et_controles():
    train, labels = beats("train")
    _, test_labels = beats("test")
    frequencies = np.bincount(labels, minlength=5)
    a, b, c = st.columns(3)
    a.metric("Apprentissage", count(len(labels)))
    b.metric("Test à part", count(len(test_labels)))
    c.metric("Classe N à l’apprentissage", pct(frequencies[0] / len(labels)))
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        scale = st.toggle("Échelle logarithmique", key="log-classes")
        figure = go.Figure(go.Bar(x=list(CLASS_CODES.values()), y=frequencies, marker_color=COLORS,
                                  text=[count(n) for n in frequencies], textposition="outside", cliponaxis=False))
        figure.update_yaxes(type="log" if scale else "linear", title_text="Battements d’apprentissage")
        chart(figure, height=295, key="effectifs")
    with right:
        target = st.selectbox("Classe du battement affiché", list(CLASSES), format_func=CLASSES.get, key="classe-eda")
        candidates = np.flatnonzero(labels == target)
        if target == 0:
            lengths = effective_signal_lengths(train[candidates])
            median_length = int(np.quantile(lengths, .5, method="nearest"))
            candidates = candidates[lengths == median_length]
            signals = train[candidates, :median_length]
            median_signal = np.median(signals, axis=0)
            distances = np.mean(np.square(signals - median_signal), axis=1)
            row = int(candidates[np.argmin(distances)])
        else:
            row = int(candidates[len(candidates) // 2])
        chart(signal_figure(train[row]), height=295, key="ecg-eda")
        if target == 0:
            st.caption(
                f"Battement N du jeu d’apprentissage, de longueur effective médiane ({median_length} échantillons), "
                "le plus proche du profil médian des battements N de cette longueur."
            )
    reperes(
        ("Intégrité de l’export", "Dimensions, valeurs manquantes, étiquettes et répétitions contrôlées. Aucun signal exactement identique entre apprentissage et test."),
        ("Le piège du score global", f"Prédire uniquement N donne {pct(frequencies[0] / len(labels))} d’exactitude en apprentissage et 0 % de rappel sur S, V, F et Q. F ne représente que {decimal(100 * frequencies[3] / len(labels), 2)} % des battements."),
        ("Trois stratégies", "Origine : poids égaux. Pondération : les classes rares pèsent plus dans la perte. Augmentation : ajout de variantes minoritaires."),
    )
    st.caption("Limite de l’export MIT-BIH : les identifiants patients sont absents. La séparation des sujets reste indéterminée.")
    with st.expander("Longueur effective des battements"):
        st.markdown("Chaque segment MIT-BIH contient 187 amplitudes. La longueur effective compte les échantillons "
                    "jusqu’au dernier point non nul. Les zéros terminaux complètent les segments plus courts.")


def augmentation():
    heading("02 · Prétraitement", "Étirer ou comprimer la partie utile",
            "Au sein d’une même classe, **l’amplitude maximale n’est pas toujours atteinte au même instant** "
            "et la **longueur effective** du segment varie aussi. Elle se mesure jusqu’au dernier échantillon non nul.")
    st.markdown(
        "Cette variabilité temporelle motive le choix d’étirer ou de comprimer les battements des classes minoritaires. "
        "On transforme un battement à la fois, puis on répartit les variantes selon les longueurs observées dans sa classe."
    )
    view = st.segmented_control(
        "Étape du prétraitement", ["Variabilité par classe", "Simulation"], default="Variabilité par classe",
        label_visibility="collapsed", key="vue-augmentation",
    )
    train, labels = beats("train")
    if view == "Simulation":
        augmentation_simulation(train, labels)
    else:
        augmentation_variability(train, labels)
    sources(1, 2)


def augmentation_variability(train, labels):
    peak_indices = train.argmax(axis=1)
    peak_times = TIME_MS[peak_indices]
    lengths = effective_signal_lengths(train)

    st.subheader("Battements superposés au sein d’une classe")
    label = st.selectbox("Classe des battements affichés", list(CLASSES), index=3,
                         format_func=CLASSES.get, key="classe-variabilite")
    in_class = np.flatnonzero(labels == label)
    early_peaks = peak_times[in_class] <= 40
    rng = np.random.default_rng(42)
    color = COLORS[label]
    figure = go.Figure()
    for rows, dash, timing in (
        (in_class[early_peaks], "solid", "Précoce"),
        (in_class[~early_peaks], "dash", "Tardif"),
    ):
        chosen = rng.choice(rows, size=min(3, len(rows)), replace=False)
        for number, row in enumerate(chosen, start=1):
            length = lengths[row]
            peak = peak_indices[row]
            figure.add_scatter(
                x=TIME_MS[:length].tolist(), y=train[row, :length].tolist(),
                name=f"{timing} {number}", mode="lines+markers", opacity=.8,
                line=dict(color=color, width=2, dash=dash),
                marker=dict(size=np.where(np.arange(length) == peak, 8, 0).tolist(), color=color),
                hovertemplate=f"Temps : %{{x}} ms<br>Amplitude : %{{y:.2f}}"
                              f"<br>Maximum à {peak_times[row]:g} ms · {length} échantillons utiles<extra>%{{fullData.name}}</extra>",
            )
    figure.update_xaxes(title_text="Temps depuis le début du segment (ms)", range=[-12, TIME_MS[-1] + 12])
    figure.update_yaxes(title_text="Amplitude normalisée", range=[-.03, 1.05])
    chart(figure, height=345, key="variabilite-battements")
    st.caption(
        "Trois exemples avec un maximum dans les 40 premières ms (trait plein) et trois avec un maximum "
        "plus tardif (pointillés). Les points marquent les maxima et les courbes s’arrêtent au dernier échantillon non nul. "
        f"Dans la classe {CLASS_CODES[label]}, {pct((~early_peaks).mean())} des battements ont un maximum après 40 ms."
    )

    left, right = st.columns(2, gap="large")
    comparisons = (
        (left, peak_times, "Instant du maximum d’amplitude", "Temps depuis le début du segment (ms)", "ms", "maximum"),
        (right, lengths, "Longueur effective", "Nombre d’échantillons utiles", "échantillons", "longueur"),
    )
    for column, values, title, axis, unit, key in comparisons:
        with column:
            st.subheader(title)
            figure = go.Figure()
            for (label, code), color in zip(CLASS_CODES.items(), COLORS, strict=True):
                low, median, high = np.quantile(values[labels == label], [.1, .5, .9], method="nearest")
                figure.add_scatter(
                    x=[median], y=[code], mode="markers", marker=dict(color=color, size=9),
                    error_x=dict(
                        symmetric=False, array=[high - median], arrayminus=[median - low],
                        color=color, thickness=3, width=0,
                    ),
                    hovertemplate=f"Classe {code}<br>Médiane : {median:g} {unit}"
                                  f"<br>P10–P90 : {low:g}–{high:g} {unit}<extra></extra>",
                    showlegend=False,
                )
            figure.update_xaxes(title_text=axis)
            figure.update_yaxes(autorange="reversed", categoryorder="array", categoryarray=list(CLASS_CODES.values()))
            chart(figure, height=235, key=f"variabilite-{key}")
    st.caption("Battements du jeu d’apprentissage. Le point marque la médiane et le trait relie les 10ᵉ et 90ᵉ percentiles.")
    st.markdown(
        "Pour **F**, le maximum survient généralement près du début du segment. "
        "Pour **S**, son instant varie davantage, tout comme la longueur effective."
    )


def augmentation_simulation(train, labels):
    target = st.selectbox("Classe à augmenter", [1, 2, 3, 4], index=2, format_func=CLASSES.get, key="classe-augmentation")
    samples = train[labels == target]
    lengths = effective_signal_lengths(samples)
    donor = int(np.argmin(np.abs(lengths - np.median(lengths))))
    length = int(lengths[donor])
    domain = sorted(set(map(int, lengths)) - {0, 1})
    default = min(domain, key=lambda value: abs(value - length * 1.35))
    target_length = st.select_slider("Longueur cible observée dans la classe (échantillons)", domain,
                                     value=default, key=f"longueur-cible-{target}")
    variant = np.zeros_like(samples[donor])
    variant[:target_length] = np.interp(np.linspace(0, length-1, target_length),
                                        np.arange(length), samples[donor, :length])
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        chart(signal_figure(samples[donor], variant=variant, show_padding=False), height=315, key="ecg-augmentation")
    with right:
        observed, frequencies = np.unique(lengths, return_counts=True)
        figure = go.Figure(go.Bar(x=observed, y=frequencies / len(lengths), marker_color=TEAL, name="Longueurs observées"))
        figure.add_vline(x=target_length, line_color=RUST, line_width=2)
        figure.update_xaxes(title_text="Longueur effective (échantillons)")
        figure.update_yaxes(title_text="Part dans la classe", tickformat=".0%")
        chart(figure, height=315, key="histogramme-augmentation")
    st.caption(f"Simulation d’un donneur de {length} échantillons vers {target_length}. "
               "La conservation de la distribution se mesure sur l’ensemble des variantes, à l’arrondi des quotas près.")
    reperes(
        ("Un donneur, une variante", "Sélection dans la même classe, interpolation de la partie utile, puis zéros jusqu’à 187 échantillons."),
        ("Quotas par longueur", "Les longueurs cibles suivent les proportions observées. Sur l’apprentissage complet, on obtient 362 355 battements, à 20 % par classe."),
        ("Effet sur la forme", "Les variations entre échantillons diminuent, notamment pour S. Donneurs et quotas sont recalculés dans l’apprentissage de chaque pli."),
    )
    with st.expander("Contrôle des distributions avant et après augmentation"):
        st.image(str(ROOT / "reports/figures/augmentation_longueurs.png"), width="stretch")
        st.caption("Le notebook 02 observe aussi une baisse de la variation entre échantillons, notamment pour S.")


def protocole():
    heading("03–06 · Méthode commune", "Comparer sur les mêmes plis",
            "Les transformations, le rééquilibrage et le réglage sont appris à l’intérieur des partitions d’apprentissage.")
    one, two, three = st.columns(3, gap="large")
    one.metric("Plis externes", "5")
    one.markdown("Mesurer les performances sur des battements tenus à l’écart à chaque tour.")
    two.metric("Plis internes", "3")
    two.markdown("Choisir les hyperparamètres des modèles classiques ou le nombre d’époques des CNN.")
    three.metric("Test commun", "21 892")
    three.markdown("Évaluer les finalistes choisis en validation après réajustement sur tout l’apprentissage.")
    st.caption("Par tour externe : réglage sur les trois plis internes, réajustement sur tout l’apprentissage du tour, puis prédiction sur le pli externe réservé.")
    st.subheader("Trois usages des métriques")
    st.markdown(
        "1. **F1(all)** pour le réglage initial et le classement. Les cinq classes ont le même poids.\n"
        "2. **F2(S,F)** pour reclasser les prédictions initiales, puis régler de nouveau les candidats étudiés.\n"
        "3. **F3(S,F)** pour choisir le modèle final à partir des prédictions de validation des candidats réajustés."
    )
    reperes(
        ("Ce que minimise le CNN", "L’entropie croisée guide l’apprentissage. Le F2(S,F) de validation interne sert à choisir le nombre d’époques."),
        ("Ce que mesure la validation externe", "Les mêmes plis servent à comparer les modèles. Le jeu de test est consulté après la sélection des finalistes."),
    )
    with st.expander("Comment le score pondère-t-il le rappel ?"):
        st.latex(r"F_\beta = \frac{(1+\beta^2)VP}{(1+\beta^2)VP+\beta^2 FN+FP}")
        st.markdown("On calcule le score pour S et pour F, puis on en fait la moyenne. Les faux négatifs pèsent "
                    "quatre fois un faux positif à β = 2, et neuf fois à β = 3. À β = 1, ce score reste un **F1 sur S et F**.")
    sources(3, 4, 5, 6)


def classical_design():
    st.subheader("Choix des classifieurs")
    st.markdown(
        """| Classifieur | Principe et rôle dans la comparaison | Paramètres explorés |
| --- | --- | --- |
| **Régression logistique** | Référence linéaire. Chaque score de classe combine les variables d’entrée avec des coefficients ajustés. | Régularisation (`C`). |
| **Forêt aléatoire** | Les 60 arbres apprennent sur des tirages avec remise et examinent des sous-ensembles aléatoires de variables. Leurs probabilités sont moyennées. | Profondeur et effectif minimal d’une feuille. |
| **SVM RBF approché** | Une projection de Fourier aléatoire approche le noyau gaussien. Un SVM linéaire dans cet espace peut séparer des classes de façon non linéaire dans l’espace de départ. | Régularisation (`C`) et dimension de la projection. |
| **XGBoost** | Les arbres sont ajoutés successivement pour améliorer les prédictions de l’ensemble. Ils exploitent les seuils et interactions entre variables. | Profondeur, taux d’apprentissage et nombre d’arbres. |"""
    )
    st.caption("Trois réglages candidats par classifieur, départagés sur les trois plis internes.")

    st.subheader("Choix de la représentation")
    st.markdown(
        """| Entrée du classifieur | Variables par battement | Question étudiée |
| --- | --- | --- |
| **Signal ECG** | 187 amplitudes ordonnées, zéros terminaux compris. | Quel résultat obtient-on avec le tracé à ses positions d’origine ? |
| **ACP** | 30 composantes des amplitudes standardisées. | Les directions de plus forte variance suffisent-elles à distinguer les classes ? |
| **MiniRocket** | 336 proportions issues des réponses de filtres courts. | Les motifs locaux aident-ils lorsque les pics se décalent au sein d’une classe ? |"""
    )

    st.subheader("Choix du rééquilibrage")
    st.markdown(
        """| Stratégie | Battements utilisés | Effet recherché |
| --- | --- | --- |
| **Origine** | Battements d’origine, de poids individuel égal. | Mesurer l’effet du déséquilibre observé. |
| **Pondération** | Mêmes battements, poids inversement proportionnel à l’effectif de leur classe. | Donner le même poids total à chaque classe dans l’ajustement du classifieur. |
| **Augmentation** | Battements d’origine et variantes étirées ou comprimées, de poids individuel égal. | Remonter chaque classe minoritaire à l’effectif de N en conservant sa distribution de longueurs. |"""
    )
    st.caption(
        "Les transformations, les poids et les variantes sont déterminés sur l’apprentissage de chaque pli. "
        "Les proportions de classes en validation restent celles des données d’origine."
    )


def minirocket_example():
    st.subheader("MiniRocket · Du tracé à une variable")
    st.markdown(
        "MiniRocket extrait des variables qu’un classifieur utilise ensuite. Il fait glisser "
        "**84 filtres prédéfinis de 9 coefficients** à plusieurs échelles sur le tracé. "
        "À chaque position, le filtre calcule une somme pondérée de neuf amplitudes."
    )
    train, labels = beats("train")
    samples = train[labels == 3]
    lengths = effective_signal_lengths(samples)
    sample = int(np.argmin(np.abs(lengths - np.median(lengths))))
    signal = samples[sample, :lengths[sample]]
    weights = np.array([-1, -1, -1, 2, 2, 2, -1, -1, -1])

    dilation_control, threshold_control, summary = st.columns(3, gap="large", vertical_alignment="center")
    with dilation_control:
        dilation = st.select_slider("Dilatation du filtre", options=[1, 2, 4], value=1, key="minirocket-dilatation")
    with threshold_control:
        threshold = st.slider("Seuil de réponse", -2.0, 2.0, .2, .05, key="minirocket-seuil")
    span = 1 + (len(weights) - 1) * dilation
    windows = np.lib.stride_tricks.sliding_window_view(signal, span)[:, ::dilation]
    responses = windows @ weights
    centers = TIME_MS[span // 2:span // 2 + len(responses)]
    above = responses > threshold
    with summary:
        st.metric("Part des réponses au-dessus du seuil (PPV)", pct(above.mean()))
        st.caption(
            f"{above.sum()} réponses sur {len(responses)}. Avec une dilatation de {dilation}, les 9 points du filtre "
            f"couvrent {span} positions du tracé."
        )

    start = int(np.argmax(responses))  # Fenêtre produisant la réponse la plus élevée.
    stop = start + span - 1
    xaxis = dict(title_text="Temps dans le segment (ms)", range=[-8, TIME_MS[len(signal) - 1] + 8])
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Battement et fenêtre du filtre")
        figure = go.Figure(go.Scatter(x=TIME_MS[:len(signal)], y=signal, line=dict(color=TEAL, width=2.3)))
        filter_samples = np.arange(start, stop + 1, dilation)
        figure.add_vrect(x0=TIME_MS[start], x1=TIME_MS[stop], fillcolor=RUST, opacity=.12, line_width=0)
        figure.add_scatter(x=TIME_MS[filter_samples], y=signal[filter_samples], mode="markers",
                           marker=dict(color=RUST, size=6))
        figure.update_layout(showlegend=False)
        figure.update_xaxes(**xaxis)
        figure.update_yaxes(title_text="Amplitude normalisée")
        chart(figure, height=235, key="minirocket-signal")
    with right:
        st.subheader("Réponse du filtre et seuil")
        figure = go.Figure(go.Scatter(x=centers, y=responses, line=dict(color=TEAL, width=2.3)))
        figure.add_hline(y=threshold, line_color=RUST, line_dash="dash", annotation_text="Seuil")
        figure.add_scatter(x=centers[above], y=responses[above], mode="markers", marker=dict(color=RUST, size=5))
        figure.update_layout(showlegend=False)
        figure.update_xaxes(**xaxis)
        figure.update_yaxes(title_text="Somme pondérée")
        chart(figure, height=235, key="minirocket-reponse")
    st.caption(
        "Exemple sur la partie utile d’un battement F. Les points à gauche indiquent les neuf amplitudes de la fenêtre "
        "qui donne la réponse maximale. Les points à droite sont les réponses qui dépassent strictement le seuil."
    )
    st.markdown(
        "Dans le benchmark, les seuils sont déterminés à partir des quantiles de réponses sur l’apprentissage de chaque pli. "
        "Chaque battement produit **336 proportions**, pour des combinaisons filtre, dilatation et seuil. "
        "En comptant les dépassements, on résume la présence de certains motifs sans conserver leur position exacte."
    )
    st.caption("[Dempster, Schmidt et Webb (2021), article MiniRocket](https://arxiv.org/abs/2012.08791)")


def classical_benchmark():
    heading("03 · Machine learning", "Quatre classifieurs, trois représentations, trois stratégies",
            "Les **36 configurations (4 × 3 × 3)** suivent les mêmes plis. On peut ainsi comparer les modalités d’un axe "
            "en gardant les deux autres fixes.")
    view = st.segmented_control(
        "Présentation du benchmark classique", ["Choix expérimentaux", "MiniRocket", "Résultats"],
        default="Choix expérimentaux", label_visibility="collapsed", key="vue-ml",
    )
    if view != "Résultats":
        if view == "MiniRocket":
            minirocket_example()
        else:
            classical_design()
        sources(3)
        return
    first, targeted = benchmark("classical")
    stage = st.segmented_control("Étape du benchmark", ["F1(all)", "Reclassement F2(S,F)", "Réglage ciblé F2(S,F)"],
                                 default="F1(all)", selection_mode="single", key="etape-classical")
    if stage == "Réglage ciblé F2(S,F)":
        initial = first[[*CONFIGURATION_COLUMNS, MEAN_F2]].rename(columns={MEAN_F2: "F2 initial"})
        ranked = targeted.merge(initial, on=CONFIGURATION_COLUMNS, validate="one_to_one").sort_values(MEAN_F2, ascending=False)
        columns = [*CONFIGURATION_COLUMNS, MEAN_F2, "F2 initial", "Recall S", "Recall F", FALSE_ALERTS]
        reading = f"{len(ranked)} candidats réglés à nouveau. Les deux colonnes F2 comparent la même configuration avant et après réglage."
    else:
        by = MEAN_F2 if stage == "Reclassement F2(S,F)" else "mean_f1"
        other = MEAN_F2 if by == "mean_f1" else "mean_f1"
        ranked = first.sort_values(by, ascending=False).head(5)
        columns = [*CONFIGURATION_COLUMNS, by, other, "Recall S", "Recall F", FALSE_ALERTS]
        reading = (
            "Top 5 après reclassement au F2(S,F) des prédictions initiales." if by == MEAN_F2
            else "Top 5 au F1(all) des prédictions issues du réglage initial."
        )
    st.dataframe(ranked_table(ranked, columns), hide_index=True, width="stretch")
    st.caption(f"{reading} Validation externe. Fausses alertes = battements N prédits S ou F, pour 1 000 N.")

    labels, archive = validation_predictions("classical", stage == "Réglage ciblé F2(S,F)")
    keys = list(ranked[CONFIGURATION_COLUMNS].itertuples(index=False, name=None))
    names = [f"{rank}. " + " · ".join(map(name, key)) for rank, key in enumerate(keys, 1)]
    compare_confusion_charts(labels, [archive[key] for key in keys], names, family="classical", stage=stage)

    with st.expander("Effet de la représentation sur le F1(all)"):
        original = first.loc[first["Strategy"].eq("Original")]
        representations = ["Samples", "Samples + PCA", "MiniRocket"]
        comparison = original.pivot(index="Model", columns="Representation", values="mean_f1")[representations]
        comparison = comparison.rename(index=name, columns=name).rename_axis("Classifieur")
        st.dataframe(comparison.style.format("{:.3f}"), width="stretch")
        st.caption("Sur données d’origine, la régression logistique passe de 0,660 avec le signal ECG à 0,872 avec MiniRocket.")
    st.subheader("Conclusion du benchmark")
    st.markdown(
        "- **La représentation compte.** MiniRocket donne le meilleur F1(all) dans les douze comparaisons "
        "à classifieur et rééquilibrage fixés. Les trois candidats retenus utilisent cette représentation.\n"
        "- **Le critère change le choix.** XGBoost sur données d’origine mène au F1(all). La forêt augmentée mène au F2(S,F). "
        "XGBoost pondéré rappelle davantage de S et F que la forêt augmentée, avec **30,8 fausses alertes pour 1 000 N contre 16,7**.\n"
        "- **Le reclassement suffit pour les grilles testées.** Le réglage ciblé au F2(S,F) retrouve les mêmes "
        "hyperparamètres dans les **15 évaluations** et les mêmes scores externes."
    )
    sources(3)


def selection_finale():
    heading("06 · Validation externe", "Donner davantage de poids aux anomalies manquées",
            "Huit candidats sont comparés au F3(S,F) : trois modèles classiques, deux CNN 1D résiduels, "
            "un CNN 2D compact et deux ResNet-18. Les courbes montrent les cinq premiers après réglage au F2(S,F).")
    reperes(
        ("Deux erreurs, deux conséquences", "Une omission peut retarder la relecture. Une fausse alerte mobilise du temps et peut être écartée à la relecture du tracé."),
        ("Poids dans la métrique", "β = 2 donne un poids de 4 aux faux négatifs, β = 3 un poids de 9, pour un faux positif de poids 1. Le coût clinique reste à mesurer."),
    )
    initial, ranking = validation_finalists()
    finalists = ranking.head(5)
    ordered, fractions = fbeta_curves(finalists)
    beta = st.slider("Poids du rappel · β", min_value=1.0, max_value=3.0, value=3.0, step=.1, key="beta-final")
    values = np.linspace(1, 3, 101)
    curves = dict(zip(ordered[CONFIGURATION_COLUMNS].itertuples(index=False, name=None),
                      mean_fbeta(values**2, fractions).T, strict=True))
    current = ordered.assign(**{"Fβ(S,F)": mean_fbeta(beta**2, fractions)})
    current = current.sort_values(["Fβ(S,F)", FALSE_ALERTS], ascending=[False, True])
    figure = go.Figure()
    for _, row in finalists.iterrows():
        figure.add_scatter(x=values, y=curves[tuple(row[CONFIGURATION_COLUMNS])], name=model_label(row), mode="lines",
                           line=dict(width=2.5), hovertemplate="β %{x:.1f} · %{y:.3f}<extra>%{fullData.name}</extra>")
    figure.add_vline(x=beta, line_color=CHART_TEXT, line_dash="dot")
    figure.update_xaxes(title_text="β", dtick=.5, range=[.98, 3.02])
    figure.update_yaxes(title_text="Fβ(S,F)")
    chart(figure, height=355, key="sensibilite")
    leader = current.iloc[0]
    st.markdown(f"À **β = {decimal(beta, 1)}**, le **{model_label(leader)}** est premier parmi ces cinq configurations, "
                f"avec un Fβ(S,F) de **{decimal(leader['Fβ(S,F)'])}**.")
    st.caption("À β = 1, le graphique donne le F1 moyen sur S et F après réglage ciblé. Le F1(all) initial portait sur les cinq classes.")
    with st.expander("Classement final en validation à β = 3", expanded=True):
        benchmark_scores = initial[[*CONFIGURATION_COLUMNS, MEAN_F2]].rename(columns={MEAN_F2: "F2 initial"})
        recap = finalists.merge(benchmark_scores, on=CONFIGURATION_COLUMNS, validate="one_to_one")
        st.dataframe(ranked_table(recap, [*CONFIGURATION_COLUMNS, *SCORE_COLUMNS, "F2 initial"]),
                     hide_index=True, width="stretch")
        st.caption("Le F2 initial est mesuré sur les prédictions du benchmark réglé au F1(all).")
        st.markdown("**Le rang dépend aussi de la précision.** XGBoost pondéré rappelle plus de S et de F que le "
                    "ResNet-18 d’origine. Sa précision sur S est de **54,2 %**, contre **89,4 %** pour le ResNet-18 d’origine.")
        st.caption("Matrices des cinq finalistes du tableau, à partir des prédictions obtenues après réglage au F2(S,F). "
                   "Le curseur β modifie le score calculé sur ces mêmes prédictions.")
        labels, predictions = finalist_validation_predictions()
        names = [f"{rank}. {model_label(row)}" for rank, (_, row) in enumerate(finalists.iterrows(), 1)]
        compare_confusion_charts(labels, predictions, names, family="selection", stage="F3(S,F)")
    st.info("Sur cette sélection, le ResNet-18 augmenté garde la tête entre β = 1 et β = 3. "
            "Le choix est fixé en validation à β = 3, avec un F3(S,F) de 0,875.")
    sources(6)


def conclusion():
    _, validation = validation_finalists()
    ranking, _, labels, predictions = test_finalists()
    selected_index = np.flatnonzero(ranking["Rang en validation"].eq(1)).item()
    selected = ranking.iloc[selected_index]
    cnn_1d_index = np.flatnonzero(ranking["Model"].eq("Residual CNN 1D") & ranking["Strategy"].eq("uniform")).item()
    cnn_1d = ranking.iloc[cnn_1d_index]
    missed_s = np.count_nonzero((labels == 1) & (predictions[selected_index] == 0))
    missed_f = np.count_nonzero((labels == 3) & (predictions[selected_index] == 0))
    missed_f_cnn_1d = np.count_nonzero((labels == 3) & (predictions[cnn_1d_index] == 0))
    heading("Bilan du projet", "Mieux repérer les battements à relire",
            f"Le **{model_label(selected)}**, retenu en validation à **β = 3**, offre le meilleur compromis "
            "parmi les modèles évalués pour donner la priorité au rappel des classes S et F.")
    validation_score, test_score, recall_s, recall_f, alerts = st.columns(5)
    validation_score.metric("F3(S,F) en validation", decimal(validation.iloc[0][MEAN_F3]))
    test_score.metric("F3(S,F) au test", decimal(selected[MEAN_F3]))
    recall_s.metric("Rappel S au test", pct(selected["Recall S"]))
    recall_f.metric("Rappel F au test", pct(selected["Recall F"]))
    alerts.metric("Fausses alertes / 1 000 N", decimal(selected[FALSE_ALERTS], 1))

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.subheader("Matrice de confusion au test")
        st.caption(f"{count(len(labels))} battements. Pourcentages par classe réelle. La diagonale donne le rappel.")
        confusion_chart(labels, predictions[selected_index], normalized=True, key="matrice-conclusion", height=285)
    with right:
        st.subheader("Ce que cela change pour la relecture")
        st.markdown(
            f"Face au CNN 1D augmenté, le ResNet-18 fait passer de **{missed_f_cnn_1d} à {missed_f}** les F classés N. "
            "Dans un tri qui signale les battements prédits anormaux, ces battements passeraient sans alerte."
        )
        st.markdown(
            f"Les fausses alertes S ou F restent proches (**{decimal(selected[FALSE_ALERTS], 1)}** contre "
            f"**{decimal(cnn_1d[FALSE_ALERTS], 1)}** pour 1 000 N). Le modèle retenu classe encore "
            f"**{missed_s} S et {missed_f} F** en N."
        )
    st.subheader("Limites et perspectives")
    reperes(
        ("Patients indépendants", "Les identifiants sont absents de l’export. Avec plus de temps, "
         "repartir des enregistrements sources pour séparer les patients et valider sur une autre cohorte."),
        ("ECG continus", "Les scores portent sur des battements déjà segmentés. Tester la chaîne complète, "
         "mesurer les alertes par heure ou par patient et définir une charge acceptable avec les relecteurs."),
        ("Robustesse du signal", "Le remplissage change certaines décisions. Comparer plusieurs traitements "
         "de fin de fenêtre et variantes d’augmentation sur tous les battements."),
    )
    st.caption("Questions et échanges · 10 minutes")
    sources(1, 2, 6, 7)
