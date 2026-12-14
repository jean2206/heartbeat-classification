"""Démonstration du tri d’un battement de test, avec ou sans rejeu CPU."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

from donnees import (
    CLASSES, MEAN_F3, ROOT, decimal, model_label, ranked_table, test_finalists,
)
from parcours import CHART_TEXT, chart, heading, reperes, signal_figure, sources
from scripts.preprocessing import CLASS_CODES
from scripts.selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


@st.cache_resource(show_spinner=False)
def load_finalist(model, filename):
    path = ROOT / filename
    with path.open("rb") as stream:
        if stream.read(8) == b"version ":
            raise ValueError(f"{path.name} est un pointeur Git LFS. Exécuter git lfs pull.")
    if path.suffix == ".joblib":
        from joblib import load

        return load(path)["pipeline"], None

    import torch

    torch.set_num_threads(2)
    if model == "ResNet-18 ECG":
        from scripts.resnet18_final import load_resnet18

        return load_resnet18(path, device="cpu")
    from scripts.cnn import load_cnn_1d

    return load_cnn_1d(path, device="cpu"), None


def predict_saved(reference, signal):
    model, settings = load_finalist(reference["Model"], reference["Model file"])
    samples = signal[None]
    if settings is not None:
        from scripts.cnn_2d import predict_cnn_2d, to_scalograms

        return int(predict_cnn_2d(model, to_scalograms(samples, **settings))[0])
    if reference["Model"] == "Residual CNN 1D":
        from scripts.cnn import predict_cnn_1d

        return int(predict_cnn_1d(model, samples)[0])
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        return int(model.predict(samples)[0])


def show_test_matrix(ranking, labels, predictions, names):
    with st.expander("Explorer les matrices de confusion au test"):
        index = st.selectbox("Configuration", list(range(len(names))), format_func=names.__getitem__, key="matrice-modele")
        normalized = st.toggle("Pourcentage par classe réelle", value=True, key="matrice-normalisee")
        matrix = confusion_matrix(labels, predictions[index], labels=list(CLASS_CODES),
                                  normalize="true" if normalized else None)
        annotations = [[f"{100 * value:.1f} %" if normalized else str(value) for value in line] for line in matrix]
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
        chart(figure, height=350, key="matrice-test")
        st.caption(f"Rang {index+1} au test · F3(S,F) = {decimal(ranking.iloc[index][MEAN_F3])}")
        st.caption("Lignes : classes réelles. Colonnes : classes prédites. En mode pourcentage, la diagonale donne le rappel par classe.")


def show_case(ranking, signals, labels, predictions, names):
    first = predictions[0]
    original = predictions[np.flatnonzero(ranking["Model"].eq("ResNet-18 ECG") & ranking["Strategy"].eq("Original")).item()]
    weighted = predictions[np.flatnonzero(ranking["Model"].eq("XGBoost") & ranking["Strategy"].eq("Weighted")).item()]
    examples = {
        "Un F reconnu par le ResNet augmenté et classé V par le ResNet d’origine": (labels == 3) & (first == 3) & (original == 2),
        "Un S classé N par le modèle retenu": (labels == 1) & (first == 0),
        "Un N signalé comme S ou F par XGBoost et laissé N par le modèle retenu":
            (labels == 0) & (first == 0) & np.isin(weighted, [1, 3]),
    }
    situation_col, row_col = st.columns([3, 1], gap="large")
    preset = situation_col.selectbox("Situation à observer", list(examples), key="cas-demo")
    pool = np.flatnonzero(examples[preset])
    rows = ([20223] if 20223 in pool else []) + [int(index) for index in pool[:20] if index != 20223]
    if not rows:
        st.info("Aucun battement de test ne correspond à cette situation.")
        return
    row = row_col.selectbox("Ligne du fichier de test", rows, key=f"battement-{list(examples).index(preset)}")
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        chart(signal_figure(signals[row]), height=265, key="ecg-demo")
        st.caption(f"Annotation du jeu de données : **{CLASSES[labels[row]]}**")
    with right:
        st.dataframe(pd.DataFrame({
            "Finaliste": names,
            "Classe prédite": [CLASS_CODES[predicted[row]] for predicted in predictions],
        }), hide_index=True, width="stretch")
        st.caption("Décisions archivées lors de l’évaluation du test commun.")
        if labels[row] == 3:
            st.caption("Pour un vrai F, une prédiction V reste un signalement d’anomalie. Une prédiction N laisse passer le battement.")
    rerun, action = st.columns([1.1, 1], vertical_alignment="bottom")
    with rerun:
        index = st.selectbox("Modèle à rejouer sur CPU", list(range(len(names))), format_func=names.__getitem__, key="modele-rejeu")
    with action:
        clicked = st.button("Relancer la prédiction", type="primary", key="rejeu-cpu")
    model = ranking.iloc[index]["Model"]
    if model == "ResNet-18 ECG":
        st.caption("Rejeu CPU : fichier sauvegardé → scalogramme du battement → cinq scores → classe prédite.")
    elif model == "Residual CNN 1D":
        st.caption("Rejeu CPU : fichier sauvegardé → signal d’origine → cinq scores → classe prédite.")
    else:
        st.caption("Rejeu CPU : pipeline sauvegardé → variables MiniRocket → classe prédite.")
    if clicked:
        try:
            with st.spinner("Calcul sur un battement…"):
                decision = predict_saved(ranking.iloc[index], signals[row])
        except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
            st.warning(f"Le rejeu local est indisponible : {error}")
        else:
            message = f"Prédiction du modèle rechargé : **{CLASS_CODES[decision]}**."
            if decision == predictions[index, row]:
                st.success(message + " Elle correspond à l’archive.")
            else:
                st.info(message + f" L’archive indique **{CLASS_CODES[predictions[index, row]]}**. "
                        "Le calcul local sur CPU peut différer du calcul archivé.")
    st.caption("Exemples choisis pour illustrer des décisions. Les scores du tableau portent sur le test complet.")


def comparaison_test():
    heading("06 · Test commun", "Le classement sur les battements réservés",
            "Les cinq finalistes choisis sur la validation sont évalués sur les **21 892 mêmes battements**, puis classés au F3(S,F).")
    ranking, _, labels, predictions = test_finalists()
    names = [model_label(row) for _, row in ranking.iterrows()]
    st.dataframe(ranked_table(ranking, [*CONFIGURATION_COLUMNS, MEAN_F3, "F1 macro", MEAN_F2,
                                        "Recall S", "Recall F", FALSE_ALERTS, "Rang en validation"],
                               index_label="Rang au test"), hide_index=True, width="stretch")
    reperes(
        ("ResNet-18 augmenté · 0,851", "Le CNN 1D augmenté atteint 0,792. Le rappel de F passe de 73,5 % à 86,4 % pour une charge comparable, de 6,5 à 6,7 alertes pour 1 000 N."),
        ("ResNet-18 d’origine · du rang 3 au rang 5", "Son rappel de F passe de 77,8 % en validation à 51,2 % au test."),
        ("Même rappel de F, davantage d’alertes", "XGBoost pondéré rappelle aussi 86,4 % des F. Il émet 34,3 fausses alertes pour 1 000 N, contre 6,7 pour le modèle retenu."),
    )
    show_test_matrix(ranking, labels, predictions, names)
    sources(6)


def demonstration():
    heading("06 · Prototype d’aide à la relecture", "Suivre une décision sur un battement",
            "Choisir un battement de test, comparer les cinq décisions archivées et rejouer le modèle souhaité.")
    ranking, signals, labels, predictions = test_finalists()
    names = [model_label(row) for _, row in ranking.iterrows()]
    show_case(ranking, signals, labels, predictions, names)
    sources(6)
