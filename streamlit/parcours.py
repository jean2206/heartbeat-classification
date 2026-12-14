"""Vues pédagogiques à partir des résultats du projet."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from donnees import (
    CLASSES, REPO, ROOT, SCORE_COLUMNS, beats, benchmark, count, decimal,
    model_label, name, pct, ranked_table, validation_finalists,
)
from scripts.fbeta_analysis import fbeta_curves, mean_fbeta
from scripts.preprocessing import CLASS_CODES, SAMPLING_RATE_HZ, effective_signal_lengths
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


TEAL = "#006c65"
NAVY = "#172b39"
RUST = "#b54a32"
COLORS = (TEAL, "#3d55a1", RUST, "#854588", "#76611d")
TIME_MS = 1000 * np.arange(187) / SAMPLING_RATE_HZ
NOTEBOOKS = {
    1: "01_EDA", 2: "02_Preprocessing", 3: "03_Machine_Learning",
    4: "04_CNN_1D", 5: "05_CNN_2D", 6: "06_Final_Comparison",
}


def sources(*numbers):
    links = [f"[Notebook {number:02}]({REPO}/blob/main/notebooks/{NOTEBOOKS[number]}.ipynb)" for number in numbers]
    st.caption(" · ".join(links))


def heading(context, title, lead):
    st.markdown(f'<p class="eyebrow">{context}</p>', unsafe_allow_html=True)
    st.header(title)
    st.markdown(lead)


def chart(figure, *, height=320, key):
    figure.update_layout(
        height=height, margin=dict(l=12, r=16, t=14, b=14), font=dict(color=NAVY, size=13),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=COLORS,
        legend=dict(orientation="h", y=-0.22, x=0),
        xaxis=dict(gridcolor="#ebefec", zeroline=False), yaxis=dict(gridcolor="#ebefec"),
    )
    st.plotly_chart(figure, key=key, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def signal_figure(signal, *, variant=None, show_padding=True):
    figure = go.Figure(go.Scatter(x=TIME_MS, y=signal, name="ECG d’origine", line=dict(color=TEAL, width=2.6)))
    if variant is not None:
        figure.add_scatter(x=TIME_MS, y=variant, name="Variante", line=dict(color=RUST, width=2, dash="dash"))
    length = int(effective_signal_lengths(signal[None])[0])
    if show_padding and 0 < length < len(signal):
        figure.add_vrect(x0=TIME_MS[length-1], x1=TIME_MS[-1], fillcolor="#dde6e1", opacity=.55,
                        layer="below", line_width=0, annotation_text="Zéros terminaux", annotation_position="top right")
    figure.update_xaxes(title_text="Temps dans le segment (ms)")
    figure.update_yaxes(title_text="Amplitude normalisée")
    return figure


def enjeu():
    left, right = st.columns([1.3, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="hero"><p class="eyebrow">Soutenance · Projet fil rouge</p>'
            '<h1>Classer les battements ECG</h1><p class="hero-lead">Repérer les battements atypiques '
            'sans multiplier les fausses alertes.</p>'
            '<p class="hero-credit">Jean Bulté · DataScientest / Liora · Cohorte mars26</p></div>',
            unsafe_allow_html=True,
        )
    with right:
        signals, labels = beats("test")
        row = int(np.flatnonzero(labels == 3)[12])
        chart(signal_figure(signals[row]), height=265, key="ecg-ouverture")
        st.caption("Exemple du jeu de test · battement annoté F")
    st.subheader("La question qui guide le projet")
    st.markdown("Quel compromis entre **anomalies manquées** et **fausses alertes** "
                "obtient-on avec des modèles classiques, des CNN 1D et des CNN 2D ?")
    st.info("Périmètre du prototype : une classe pour un battement déjà segmenté dans MIT-BIH.")
    sources(1, 6)


def donnees_ecg():
    heading("01 · Exploration", "Un export exploitable, des classes très inégales",
            "Une ligne représente **187 amplitudes normalisées** à 125 Hz, puis une étiquette parmi N, S, V, F et Q.")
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
        row = int(candidates[len(candidates) // 2])
        chart(signal_figure(train[row]), height=295, key="ecg-eda")
    st.markdown("**Contrôles du notebook.** Aucune valeur manquante et aucun signal exactement commun aux "
                "deux fichiers MIT-BIH. Sans identifiant patient, la séparation des sujets reste indéterminée.")
    st.markdown("**Réponse au déséquilibre.** Comparer les données d’origine, la pondération de la perte et l’augmentation des classes minoritaires.")
    sources(1, 2)


def augmentation():
    heading("02 · Prétraitement", "Étirer ou comprimer la partie utile",
            "L’histogramme de longueurs effectives de chaque classe fixe les quotas. Les donneurs viennent du pli d’apprentissage.")
    train, labels = beats("train")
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
    with st.expander("Contrôle des distributions avant et après augmentation"):
        st.image(str(ROOT / "reports/figures/augmentation_longueurs.png"), width="stretch")
        st.caption("Le notebook 02 observe aussi une baisse de la variation entre échantillons, notamment pour S.")
    sources(2)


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
    st.subheader("Trois usages des métriques")
    st.markdown(
        "1. **F1(all)** pour le réglage initial et le classement sur les cinq classes.\n"
        "2. **F2(S,F)** pour relire les mêmes prédictions, puis régler de nouveau les candidats étudiés.\n"
        "3. **F3(S,F)** pour choisir le modèle final en validation, sur les prédictions après réglage ciblé."
    )
    with st.expander("Comment le score pondère-t-il le rappel ?"):
        st.latex(r"F_\beta = \frac{(1+\beta^2)VP}{(1+\beta^2)VP+\beta^2 FN+FP}")
        st.markdown("On calcule le score pour S et pour F, puis on en fait la moyenne. Les faux négatifs pèsent "
                    "quatre fois un faux positif à β = 2, et neuf fois à β = 3. À β = 1, ce score reste un **F1 sur S et F**.")
    sources(3, 4, 5, 6)


BENCHMARKS = {
    "classical": ("03 · Machine learning", "Quatre classifieurs, trois représentations, trois stratégies",
                  "Régression logistique, forêt aléatoire, SVM RBF approché et XGBoost. "
                  "Signal brut, ACP ou MiniRocket, avec origine, pondération ou augmentation.", 3),
    "cnn_1d": ("04 · Deep learning 1D", "Apprendre les filtres directement sur l’ECG",
               "Deux architectures, compacte ou résiduelle, croisées avec les trois stratégies. "
               "Le raccourci résiduel transmet les réponses déjà extraites et les convolutions du bloc les ajustent.", 4),
    "cnn_2d": ("05 · Deep learning 2D", "Passer du tracé au scalogramme",
               "Un compact 2D et un ResNet-18 adapté à l’ECG, chacun avec les trois stratégies. "
               "La transformée en ondelettes décrit les réponses locales de 3 à 15 Hz.", 5),
}


def family_benchmark(family):
    context, title, description, notebook = BENCHMARKS[family]
    heading(context, title, description)
    first, targeted = benchmark(family)
    stage = st.segmented_control("Étape du benchmark", ["F1(all)", "Reclassement F2(S,F)", "Réglage ciblé F2(S,F)"],
                                 default="F1(all)", selection_mode="single", key=f"etape-{family}")
    if stage == "Réglage ciblé F2(S,F)":
        initial = first[[*CONFIGURATION_COLUMNS, MEAN_F2]].rename(columns={MEAN_F2: "F2 initial"})
        ranked = targeted.merge(initial, on=CONFIGURATION_COLUMNS, validate="one_to_one").sort_values(MEAN_F2, ascending=False)
        columns = [*CONFIGURATION_COLUMNS, MEAN_F2, "F2 initial", "Recall S", "Recall F", FALSE_ALERTS]
    else:
        scores = first
        if family == "classical":
            representation = st.selectbox("Filtrer par représentation", ["Toutes", *first["Representation"].unique()],
                                          format_func=name, key="representation-ml")
            if representation != "Toutes":
                scores = scores.loc[scores["Representation"].eq(representation)]
        by = MEAN_F2 if stage == "Reclassement F2(S,F)" else "mean_f1"
        other = MEAN_F2 if by == "mean_f1" else "mean_f1"
        ranked = scores.sort_values(by, ascending=False).head(5)
        columns = [*CONFIGURATION_COLUMNS, by, other, "Recall S", "Recall F", FALSE_ALERTS]
    st.dataframe(ranked_table(ranked, columns), hide_index=True, width="stretch")
    st.caption("Validation externe. Fausses alertes = battements N prédits S ou F, pour 1 000 N.")

    if family == "classical":
        st.markdown("**À retenir.** XGBoost + MiniRocket sur données d’origine mène au F1(all) (**0,890**). "
                    "La forêt MiniRocket augmentée mène au F2(S,F) (**0,759**). "
                    "Le réglage ciblé des trois configurations retenues retrouve les mêmes hyperparamètres sur les cinq plis.")
        with st.expander("MiniRocket, en une opération"):
            st.markdown("Plusieurs filtres temporels et dilatations balaient le signal. Une variable mesure "
                        "la proportion de positions où la réponse dépasse le seuil appris. Le classifieur reçoit ces proportions.")
    elif family == "cnn_1d":
        st.markdown("**À retenir.** Le résiduel sur données d’origine mène au F1(all) (**0,923**). "
                    "Le réglage ciblé fait passer le résiduel augmenté de **0,829 à 0,841** au F2(S,F). "
                    "Pour le résiduel d’origine, le score passe de **0,813 à 0,774**.")
        with st.expander("Du signal aux cinq scores"):
            model = st.radio("Architecture 1D", ["Compact", "Résiduel"], horizontal=True, key="architecture-1d")
            file = "cnn_1d_compact.png" if model == "Compact" else "cnn_1d_residuel.png"
            st.image(str(ROOT / "reports/figures" / file), width="stretch")
    else:
        st.markdown("**À retenir.** Le ResNet-18 sur données d’origine mène au F1(all) (**0,909**). "
                    "Le réglage ciblé porte son F2(S,F) de **0,773 à 0,816** et celui du ResNet-18 augmenté de **0,781 à 0,865**.")
        with st.expander("Du battement au scalogramme et au réseau 2D"):
            diagram = st.radio("Vue 2D", ["Scalogrammes", "Compact", "ResNet-18"], horizontal=True, key="architecture-2d")
            files = {"Scalogrammes": "scalogrammes_mit_bih.png", "Compact": "cnn_2d.png", "ResNet-18": "cnn_2d_resnet18.png"}
            st.image(str(ROOT / "reports/figures" / files[diagram]), width="stretch")
    sources(notebook)


def selection_finale():
    heading("06 · Validation externe", "Donner davantage de poids aux anomalies manquées",
            "Les huit candidats suivis sont comparés au F3(S,F). La figure montre les cinq premiers du classement final, "
            "sur leurs prédictions après réglage au F2(S,F).")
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
    figure.add_vline(x=beta, line_color=NAVY, line_dash="dot")
    figure.update_xaxes(title_text="β", dtick=.5, range=[.98, 3.02])
    figure.update_yaxes(title_text="Fβ(S,F)")
    chart(figure, height=355, key="sensibilite")
    leader = current.iloc[0]
    st.markdown(f"À **β = {decimal(beta, 1)}**, le **{model_label(leader)}** est premier parmi ces cinq configurations, "
                f"avec un Fβ(S,F) de **{decimal(leader['Fβ(S,F)'])}**.")
    with st.expander("Classement final en validation à β = 3"):
        benchmark_scores = initial[[*CONFIGURATION_COLUMNS, MEAN_F2]].rename(columns={MEAN_F2: "F2 initial"})
        recap = finalists.merge(benchmark_scores, on=CONFIGURATION_COLUMNS, validate="one_to_one")
        st.dataframe(ranked_table(recap, [*CONFIGURATION_COLUMNS, *SCORE_COLUMNS, "F2 initial"]),
                     hide_index=True, width="stretch")
        st.caption("Le F2 initial est mesuré sur les prédictions du benchmark réglé au F1(all).")
    st.info("Le choix du projet est fixé à β = 3, sur la validation : ResNet-18 augmenté, F3(S,F) de 0,875.")
    sources(6)


def conclusion():
    heading("06 · Bilan", "Un modèle retenu, des vérifications encore nécessaires",
            "Le **ResNet-18 augmenté** conserve la première place au test commun, avec **0,851 au F3(S,F)**.")
    a, b, c = st.columns(3)
    a.metric("Rappel S", "85,6 %")
    b.metric("Rappel F", "86,4 %")
    c.metric("Fausses alertes / 1 000 N", "6,7")
    st.subheader("Suite de l’étude")
    st.markdown(
        "- Reconstituer des partitions disjointes par patient pour mesurer la généralisation.\n"
        "- Évaluer les battements où l’augmentation ou le remplissage modifient la décision.\n"
        "- Définir une charge d’alertes acceptable à l’échelle d’un ECG complet et d’un patient."
    )
    st.caption("Questions et échanges · 10 minutes")
    sources(1, 2, 6)
