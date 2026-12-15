"""Architectures et résultats archivés des deux benchmarks CNN."""

import streamlit as st

from donnees import RESULTS, ROOT, benchmark, count, model_label, name, ranked_table, validation_predictions
from parcours import compare_confusion_charts, heading, reperes, sources
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


CNN_MODELS = {
    "cnn_1d": ("Compact CNN 1D", "Residual CNN 1D"),
    "cnn_2d": ("CNN 2D compact", "ResNet-18 ECG"),
}
ARCHITECTURES = {
    "Compact CNN 1D": (
        "cnn_1d_compact.png",
        "Référence simple sur le signal ECG, construite avec les briques vues en formation.",
        "Trois blocs de **16, 32 et 64 canaux**. Le max pooling ramène **187 positions à 93 puis 46**. "
        "La moyenne temporelle donne 64 variables.",
    ),
    "Residual CNN 1D": (
        "cnn_1d_residuel.png",
        "Évaluer l’apport de blocs résiduels sur le même signal ECG.",
        "**Cinq blocs résiduels à 32 canaux**. Le raccourci s’ajoute à la sortie convolutive avant le max pooling. "
        "La moyenne finale donne 32 variables.",
    ),
    "CNN 2D compact": (
        "cnn_2d.png",
        "Transposer le CNN compact au scalogramme pour disposer d’une référence 2D.",
        "Trois blocs de **8, 16 et 32 canaux**. Le max pooling réduit la grille de **16 × 187 à 4 × 46**. "
        "La moyenne adaptative conserve deux bandes par canal.",
    ),
    "ResNet-18 ECG": (
        "cnn_2d_resnet18.png",
        "Évaluer un réseau résiduel plus profond, issu de la vision, sur les mêmes scalogrammes.",
        "**Quatre étages résiduels**, de 64 à 512 canaux. Une projection **1 × 1** adapte le raccourci "
        "quand les dimensions changent. La moyenne finale donne 1 024 variables.",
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
CONCLUSIONS = {
    "cnn_1d": (
        "- **Le résiduel est retenu dans les deux cas.** Sur données d’origine, il arrive en tête du benchmark initial "
        "au F1(all). Avec augmentation, il mène au F2(S,F), et le réglage ciblé porte son score de validation à **0,841**.\n"
        "- **Au test, la référence augmentée améliore surtout le rappel de S.** Entre les deux références, "
        "le F2(S,F) passe de **0,726 à 0,794**. Le rappel gagne 17,6 points sur S et 2,5 sur F, "
        "avec davantage de fausses alertes sur les battements N."
    ),
    "cnn_2d": (
        "- **Les deux références sont des ResNet-18.** Le modèle d’origine mène au F1(all) du benchmark initial. "
        "Le réglage ciblé améliore le F2(S,F) des deux stratégies et place le modèle augmenté en tête à **0,865** en validation.\n"
        "- **Au test, la référence augmentée reconnaît davantage de S et de F.** Entre les deux références, "
        "le F2(S,F) passe de **0,786 à 0,843**. Le rappel gagne 8,1 points sur S et 10,5 sur F, "
        "avec davantage de fausses alertes sur les battements N."
    ),
}


def cnn_benchmark(family):
    one_dimensional = family == "cnn_1d"
    views = ["Architectures", "Résultats"]
    if one_dimensional:
        heading("04 · Deep learning 1D", "Réseaux de neurones convolutifs 1D",
                "Les deux réseaux reçoivent les **187 amplitudes** du battement. On les compare sur les mêmes plis "
                "avec les données d’origine, la pondération et l’augmentation.")
    else:
        heading("05 · Deep learning 2D", "Réseaux de neurones convolutifs 2D",
                "Les deux réseaux sont comparés sur les mêmes plis avec les mêmes stratégies de rééquilibrage.")
        views.insert(0, "Scalogramme")
    view = st.segmented_control(
        "Vue du benchmark CNN", views, default=views[0], label_visibility="collapsed", key=f"vue-{family}",
    ) or views[0]
    if view == "Scalogramme":
        show_scalogram()
    elif view == "Résultats":
        show_results(family)
    else:
        show_architecture(family)
    sources(4 if one_dimensional else 5)


def show_scalogram():
    reperes(
        ("Une dimension supplémentaire", "L’axe des pseudo-fréquences fait ressortir les variations lentes et rapides "
         "du signal et montre à quel moment elles apparaissent."),
        ("Transformée en ondelettes", "L’ondelette chapeau mexicain balaie le tracé à plusieurs échelles. "
         "La carte représente la puissance des réponses, compressée par logarithme."),
        ("Entrée du CNN 2D", "Un canal de 16 pseudo-fréquences entre 3 et 15 Hz et 187 instants. "
         "Le réseau peut combiner des motifs dans le temps et entre fréquences."),
    )
    st.image(str(ROOT / "reports/figures/scalogrammes_mit_bih.png"), width="stretch")


def show_architecture(family):
    models = CNN_MODELS[family]
    model = st.radio("Architecture", models, format_func=name, horizontal=True, key=f"architecture-{family}")
    diagram, reason, layers = ARCHITECTURES[model]

    choice, structure, classifier = st.columns([1, 1.65, 1], gap="medium")
    with choice.container(border=True):
        st.markdown("**Choix de l’architecture**")
        st.markdown(reason)
        if model == "Residual CNN 1D":
            st.caption("[Kachuee et al. (2018), figure 2](https://arxiv.org/abs/1805.00794)")
        elif model == "ResNet-18 ECG":
            st.caption("[He et al. (2016)](https://arxiv.org/abs/1512.03385)")
    with structure.container(border=True):
        st.markdown("**Structure du réseau**")
        st.markdown(layers)
    with classifier.container(border=True):
        st.markdown("**Classification**")
        st.markdown("Dropout de 20 % à l’entraînement, puis une couche linéaire à **5 sorties**. "
                    "L’`argmax` choisit la classe.")
    st.image(str(ROOT / "reports/figures" / diagram), width="stretch")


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

    names = [model_label(row) for _, row in scores.iterrows()]
    compare_confusion_charts(labels, predictions, names, family=family, stage=stage, defaults=defaults)
    st.subheader("Conclusion du benchmark")
    st.markdown(CONCLUSIONS[family])
