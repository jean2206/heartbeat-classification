"""Architectures, apprentissage et résultats archivés des deux benchmarks CNN."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from donnees import RESULTS, ROOT, STRATEGIES, benchmark, count, model_label, name, ranked_table
from parcours import RUST, TEAL, chart, confusion_chart, heading, sources
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


CNN_MODELS = {
    "cnn_1d": ("Compact CNN 1D", "Residual CNN 1D"),
    "cnn_2d": ("CNN 2D compact", "ResNet-18 ECG"),
}
ARCHITECTURES = {
    "Compact CNN 1D": (
        "cnn_1d_compact.png",
        "Trois blocs convolutifs transforment le tracé en **16, 32 puis 64 canaux** avec des filtres de 7, 5 puis 3 points.",
        "Les convolutions préservent la longueur par padding. Le max pooling retient le maximum de chaque paire aux "
        "deux premiers blocs et ramène **187 positions à 93 puis 46**. La moyenne temporelle fournit 64 variables.",
    ),
    "Residual CNN 1D": (
        "cnn_1d_residuel.png",
        "Une convolution projette le signal sur **32 canaux**, puis **cinq blocs résiduels** appliquent chacun deux convolutions de 5 points.",
        "Le raccourci transmet l’entrée du bloc jusqu’à l’addition avec les réponses convolutives. Le max pooling "
        "intervient après l’addition. Il reste 5 positions par canal, moyennées en 32 variables.",
    ),
    "CNN 2D compact": (
        "cnn_2d.png",
        "Trois blocs apprennent des motifs de **3 × 5** puis de **3 × 3** positions dans le plan temps–fréquence. "
        "Le nombre de canaux passe de 8 à 16 puis 32.",
        "Le max pooling 2 × 2 des deux premiers blocs ramène la grille de **16 × 187 à 8 × 93 puis 4 × 46**. "
        "La moyenne adaptative conserve deux bandes fréquentielles par canal, soit 64 variables.",
    ),
    "ResNet-18 ECG": (
        "cnn_2d_resnet18.png",
        "L’entrée à un canal est suivie de **quatre étages de deux blocs résiduels**, avec 64, 128, 256 puis 512 canaux.",
        "La première convolution réduit seulement l’axe du temps. Entre les étages, une projection 1 × 1 du raccourci "
        "adapte ses dimensions à celles de la branche principale avant l’addition. La moyenne adaptative conserve "
        "deux positions fréquentielles par canal, soit 1 024 variables.",
    ),
}
F1, RECLASSIFIED, F2, TEST = "F1(all)", "Reclassement F2(S,F)", "Réglage ciblé F2(S,F)", "Test"
SELECTION = "Critère de sélection"
READING = {
    "cnn_1d": {
        F1: "Sur données d’origine, le résiduel améliore le F1(all) de **0,832 à 0,923**. "
            "La diagonale des matrices montre le gain de rappel pour S (51,5 % → 83,5 %) et F (56,3 % → 76,3 %).",
        RECLASSIFIED: "Le résiduel augmenté prend la tête au F2(S,F) (**0,829**). Il reconnaît davantage de S et F, "
                      "avec 12,0 fausses alertes pour 1 000 N contre 3,6 sur données d’origine.",
        F2: "Le réglage ciblé fait passer le résiduel augmenté de **0,829 à 0,841**. Sur données d’origine, "
            "le F2(S,F) baisse de **0,813 à 0,774**.",
        TEST: "Le rappel de S passe de **66,9 % à 84,5 %** entre la référence d’origine et la référence augmentée. "
              "Les fausses alertes passent de 0,6 à 6,5 pour 1 000 N.",
    },
    "cnn_2d": {
        F1: "Sur données d’origine, le ResNet-18 améliore le F1(all) de **0,773 à 0,909**. "
            "La diagonale des matrices montre le gain de rappel pour S (51,3 % → 80,6 %) et F (30,7 % → 69,3 %).",
        RECLASSIFIED: "Le ResNet-18 augmenté prend la tête au F2(S,F) (**0,781**). Il reconnaît davantage de S et F, "
                      "avec 25,3 fausses alertes pour 1 000 N contre 2,7 sur données d’origine.",
        F2: "Le réglage ciblé améliore le ResNet-18 augmenté (**0,781 → 0,865**) et celui sur données d’origine "
            "(**0,773 → 0,816**). Les fausses alertes diminuent pour le modèle augmenté, de 25,3 à 7,3 pour 1 000 N.",
        TEST: "Le rappel de F passe de **75,9 % à 86,4 %** entre la référence d’origine et la référence augmentée. "
              "Les fausses alertes passent de 3,0 à 6,7 pour 1 000 N.",
    },
}


def cnn_benchmark(family):
    one_dimensional = family == "cnn_1d"
    if one_dimensional:
        heading("04 · Deep learning 1D", "Apprendre les filtres directement sur l’ECG",
                "Les deux réseaux reçoivent les **187 amplitudes** du battement. On les compare sur les mêmes plis "
                "avec les données d’origine, la pondération et l’augmentation.")
    else:
        heading("05 · Deep learning 2D", "Apprendre sur une carte temps–fréquence",
                "Les deux réseaux reçoivent un scalogramme à **16 fréquences × 187 instants** dans un seul canal. "
                "On les compare avec les mêmes trois stratégies de rééquilibrage.")
    view = st.segmented_control(
        "Vue du benchmark CNN", ["Architectures", "Apprentissage", "Résultats"],
        default="Architectures", label_visibility="collapsed", key=f"vue-{family}",
    )
    if view == "Apprentissage":
        show_learning(family)
    elif view == "Résultats":
        show_results(family)
    else:
        show_architecture(family)
    sources(4 if one_dimensional else 5)


def show_architecture(family):
    if family == "cnn_2d":
        with st.expander("Du battement au scalogramme"):
            st.markdown(
                "L’ondelette chapeau mexicain parcourt le battement à différentes échelles. "
                "La carte représente la puissance des réponses, compressée par logarithme, de 3 à 15 Hz. "
                "Chaque colonne correspond à un instant du tracé."
            )
            st.image(str(ROOT / "reports/figures/scalogrammes_mit_bih.png"), width="stretch")
    models = CNN_MODELS[family]
    model = st.radio("Architecture", models, format_func=name, horizontal=True, key=f"architecture-{family}")
    diagram, lead, detail = ARCHITECTURES[model]
    st.markdown(lead)
    st.image(str(ROOT / "reports/figures" / diagram), width="stretch")
    st.markdown(detail)
    st.caption("Le compact sert de référence expérimentale. Le dropout de 20 % intervient à l’apprentissage. "
               "La couche finale produit cinq scores et l’argmax choisit la classe.")
    if model == "Residual CNN 1D":
        st.caption("Le réseau reprend le principe des cinq blocs de [Kachuee et al. (2018), figure 2](https://arxiv.org/abs/1805.00794).")
    elif model == "ResNet-18 ECG":
        st.caption("ResNet-18 est adapté au scalogramme ECG et entraîné depuis une initialisation aléatoire. "
                   "[He et al. (2016)](https://arxiv.org/abs/1512.03385)")


@st.cache_data(show_spinner=False)
def learning_history(family, targeted):
    directory = RESULTS / family
    if targeted:
        if family == "cnn_1d":
            history = pd.read_csv(directory / "f2_cnn_1d_tuning.csv")
            selected = pd.read_csv(directory / "f2_cnn_1d_folds.csv")
        else:
            history = pd.read_csv(directory / "resnet18_validation_losses.csv")
            selected = pd.read_csv(directory / "resnet18_validation_folds.csv").query(
                "`Réglage` == 'F2' and Model == 'ResNet-18 ECG'"
            )
        return history.loc[history["Stage"].eq("Validation interne")], selected
    if family == "cnn_1d":
        return pd.read_csv(directory / "cnn_1d_f1_learning_curves.csv"), None
    compact, resnet = CNN_MODELS[family]
    history = pd.concat([
        pd.read_csv(directory / "cnn_2d_compact_f1_learning_curves.csv").assign(Model=compact),
        pd.read_csv(directory / "resnet18_f1_learning_curves.csv").loc[lambda data: data["Fold"].eq(1) & data["Inner fold"].eq(1)]
        .assign(Model=resnet),
    ], ignore_index=True)
    return history, None


def show_learning(family):
    criterion = st.segmented_control("Critère de réglage", [F1, F2], default=F1, key=f"courbes-critere-{family}")
    targeted = criterion == F2
    history, selected = learning_history(family, targeted)
    left, right = st.columns(2, gap="large")
    strategy = left.selectbox("Stratégie", ["Original", "uniform"] if targeted else list(STRATEGIES),
                              format_func=name, key=f"courbes-strategie-{family}-{targeted}")
    trace = history.loc[history["Strategy"].eq(strategy)]
    if targeted:
        fold = right.selectbox("Pli externe", sorted(trace["Fold"].unique()), key=f"courbes-pli-{family}")
        trace = trace.loc[trace["Fold"].eq(fold)]
        selected_epoch = selected.loc[selected["Strategy"].eq(strategy) & selected["Fold"].eq(fold), "Epochs"].item()
        st.caption("Pertes agrégées sur les trois plis internes. Le F2(S,F) est calculé sur leurs prédictions réunies.")
    else:
        model = right.selectbox("Architecture", CNN_MODELS[family], format_func=name, key=f"courbes-modele-{family}")
        trace = trace.loc[trace["Model"].eq(model)]
        selected_epoch = trace.loc[trace["Selected"], "Epoch"].item()
        st.caption("Premier pli interne du premier tour externe. Le réglage du benchmark retient la médiane des trois meilleures époques internes.")

    trace = trace.sort_values("Epoch")
    panels = [
        ("Entropie croisée", "Validation loss", "Train loss"),
        ("F2(S,F)" if targeted else "F1(all)", MEAN_F2 if targeted else "Validation F1", None if targeted else "Train F1"),
    ]
    for column, (title, validation, training) in zip(st.columns(2, gap="large"), panels, strict=True):
        with column:
            st.subheader(title)
            figure = go.Figure()
            if training:
                figure.add_scatter(x=trace["Epoch"], y=trace[training], name="Entraînement",
                                   line=dict(color=RUST, dash="dash"))
            figure.add_scatter(x=trace["Epoch"], y=trace[validation], name="Validation interne", line=dict(color=TEAL))
            figure.add_vline(x=selected_epoch, line_color="#a9bdc9", line_dash="dot")
            figure.update_layout(showlegend=False)
            figure.update_xaxes(title_text="Époque", tickmode="array", tickvals=[1, 5, 10, 15, 20, 25, 30])
            if validation != "Validation loss":
                figure.update_yaxes(range=[0, 1.02])
            chart(figure, height=245, key=f"courbe-{family}-{validation}")
    st.caption(
        f"Le repère vertical indique l’époque retenue ({selected_epoch}). Les tirets montrent l’entraînement "
        "et le trait plein la validation interne. L’optimiseur réduit la perte d’entraînement. "
        "La perte de validation est calculée sur les battements réservés, sans poids de classe."
    )
    if targeted:
        st.markdown(
            "Le réglage ciblé retient l’époque au meilleur **F2(S,F)** interne. Le plafond passe de 20 à 30 époques "
            "et la patience de 4 à 6. Les écarts de résultats reflètent l’ensemble de ces changements."
        )
    elif family == "cnn_1d":
        st.markdown(
            "Sur ce pli, les trajectoires sont plus régulières sur données d’origine qu’avec pondération, "
            "qui donne plus d’influence aux battements rares dans chaque lot. "
            "Le résiduel augmenté s’arrête après **7 époques**, contre **19** sur données d’origine. "
            "Une époque augmentée parcourt environ quatre fois plus de battements."
        )
    else:
        st.markdown(
            "Sur ce pli, le ResNet-18 est plus fluctuant avec pondération, qui donne plus d’influence "
            "aux battements rares dans chaque lot. Il s’arrête après **11 époques** "
            "sur données d’origine comme avec augmentation. Le compact s’arrête après **17** époques avec augmentation, contre **20** sur données d’origine."
        )


@st.cache_data(show_spinner=False)
def validation_predictions(family, targeted):
    if family == "cnn_1d":
        filename = "f2_cnn_1d_predictions.npz" if targeted else "cnn_1d_f1_validation_predictions.npz"
    else:
        filename = "resnet18_validation_predictions.npz"
    with np.load(RESULTS / family / filename, allow_pickle=False) as archive:
        labels = archive["labels"]
        keys = archive["configurations"]
        predictions = archive["predictions"]
    tuning = "F2" if targeted else "F1 macro"
    return labels, {tuple(key[:3]): predicted for key, predicted in zip(keys, predictions, strict=True)
                    if len(key) == 3 or key[3] == tuning}


@st.cache_data(show_spinner=False)
def cnn_test_scores(family):
    from scripts.cnn_1d_test_comparison import load_test_predictions
    from scripts.notebook_display import test_scores

    filename = ("cnn_1d_vs_classical_test_predictions.npz" if family == "cnn_1d"
                else "resnet18_vs_1d_classical_test_predictions.npz")
    candidates, labels, predictions = load_test_predictions(RESULTS / "comparison" / filename)
    relevant = candidates["Model"].isin(CNN_MODELS[family])
    predictions = predictions[relevant]
    scores = test_scores(candidates.loc[relevant], labels, predictions)
    return scores, labels, predictions


def show_results(family):
    stage = st.segmented_control("Étape du benchmark", [F1, RECLASSIFIED, F2, TEST],
                                 default=F1, key=f"résultats-{family}")
    details = ["Recall S", "Precision S", "Recall F", "Precision F", FALSE_ALERTS]
    if stage == TEST:
        scores, labels, predictions = cnn_test_scores(family)
        scores[SELECTION] = scores[SELECTION].map({"F1 macro": F1, "F2": "F2(S,F)"})
        table = ranked_table(scores, [SELECTION, "Model", "Strategy", "F1 macro", MEAN_F2, *details]).drop(columns="Rang")
        st.caption(f"Deux références choisies en validation et évaluées sur les {count(len(labels))} battements du test.")
        defaults = [0, 1]
    else:
        initial, targeted = benchmark(family)
        labels, archive = validation_predictions(family, stage == F2)
        if stage == F2:
            before = initial[[*CONFIGURATION_COLUMNS, MEAN_F2]].rename(columns={MEAN_F2: "F2 initial"})
            scores = targeted.merge(before, on=CONFIGURATION_COLUMNS, validate="one_to_one").sort_values(MEAN_F2, ascending=False)
            columns = [MEAN_F2, "F2 initial", "mean_f1"]
            st.caption("Deux réseaux réglés à nouveau. Le tableau compare le F2(S,F) externe avant et après réglage ciblé.")
        elif stage == RECLASSIFIED:
            scores = initial.loc[initial["Strategy"].isin(("Original", "uniform"))].sort_values(MEAN_F2, ascending=False)
            columns = [MEAN_F2, "mean_f1"]
            st.caption("Les quatre configurations sur données d’origine ou augmentées sont reclassées au F2(S,F) avec leurs prédictions initiales.")
        else:
            scores = initial.sort_values("mean_f1", ascending=False)
            columns = ["mean_f1", MEAN_F2]
            st.caption("Top 5 au F1 macro moyen des cinq plis externes. Les matrices couvrent les six configurations.")
        scores = scores.reset_index(drop=True)
        table = ranked_table(scores.head(5), ["Model", "Strategy", *columns, *details])
        predictions = [archive[key] for key in scores[CONFIGURATION_COLUMNS].itertuples(index=False, name=None)]
        defaults = ([scores.index[scores["Model"].eq(model) & scores["Strategy"].eq("Original")].item()
                     for model in CNN_MODELS[family]] if stage == F1 else [0, 1])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Les fausses alertes comptent les N prédits S ou F pour 1 000 N.")
    st.markdown(READING[family][stage or F1])

    st.subheader("Matrices de confusion")
    st.caption(
        ("Battements du test." if stage == TEST else "Prédictions hors pli regroupées en validation externe.")
        + " Les lignes donnent les classes réelles et les colonnes les classes prédites. En pourcentage, la diagonale donne le rappel."
    )
    normalized = st.toggle("Pourcentage par classe réelle", value=True, key=f"matrice-normalisée-{family}")
    names = [model_label(row) for _, row in scores.iterrows()]
    sides = ["Configuration à gauche", "Configuration à droite"]
    for column, default, side in zip(st.columns(2, gap="large"), defaults, sides, strict=True):
        with column:
            index = st.selectbox(side, list(range(len(names))), index=default,
                                 format_func=names.__getitem__, key=f"matrice-{family}-{stage}-{side}")
            confusion_chart(labels, predictions[index], normalized=normalized, key=f"cnn-matrice-{family}-{stage}-{side}")
