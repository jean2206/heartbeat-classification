"""Lecture des cartes Grad-CAM et des erreurs du modèle retenu."""

import base64
import json

import streamlit as st

from donnees import ROOT, count
from parcours import heading, reperes, sources


NOTEBOOK = ROOT / "notebooks" / "07_Interpretability.ipynb"
ATLAS_CELL = "cartes-moyennes-par-classe"
F_EXAMPLES = {
    20223: (
        "Le battement de fusion est correctement classé F.",
        "Selon Grad-CAM, une région du signal utile située avant le pic vers 540 ms soutient le score de F.",
    ),
    20219: (
        "Le battement de fusion est classé N. La carte F se concentre surtout sur le remplissage en fin de fenêtre.",
        "La cause reste indéterminée. Le battement reste classé N après les deux modifications du remplissage testées.",
    ),
    7691: (
        "Un battement normal est classé F. La carte F souligne le début du tracé, comme pour le F bien classé.",
        "Le modèle pourrait s’appuyer sur des motifs précoces communs aux deux battements.",
    ),
}
CASES = {
    "F → V · Fusion classée ventriculaire": (
        "cam-f-vers-v", 0,
        "Sur la ligne 20 125, les cartes F et V se recouvrent au début du battement. "
        "Le modèle donne **58,6 % à V** et **41,4 % à F**. Une transition plus progressive vers zéro "
        "en fin de fenêtre fait passer cet exemple de V à F et corrige **7 des 17 F classés V**.",
    ),
    "S → N · Battement supraventriculaire manqué": (
        "resnet18-cartes-cible-n", 0,
        "Sur la ligne 18 552, la carte S est surtout active au début dans la bande basse. "
        "La carte N couvre davantage le milieu du segment. En prolongeant la dernière amplitude "
        "utile, le modèle récupère **17 des 64 S classés N** qui ont du remplissage. "
        "Cet exemple reste classé N.",
    ),
    "F → N · Fusion manquée": (
        "resnet18-cartes-cible-n", 1,
        "Sur la ligne 20 219, la carte F se concentre sur le remplissage et la carte N sur le début "
        "du signal. Aucune des deux variantes du remplissage ne rétablit F pour les **cinq F classés N**. "
        "La cause de ces erreurs reste ouverte.",
    ),
}


@st.cache_data(show_spinner=False)
def grad_cam_figures(notebook_source):
    cells = json.loads(notebook_source)["cells"]
    wanted = {ATLAS_CELL} | {cell_id for cell_id, _, _ in CASES.values()}
    figures = {}
    for cell in cells:
        if cell.get("id") in wanted:
            figures[cell["id"]] = [
                base64.b64decode("".join(output["data"]["image/png"]))
                for output in cell.get("outputs", [])
                if "image/png" in output.get("data", {})
            ]
    if not figures.get(ATLAS_CELL) or any(
        len(figures.get(cell_id, [])) <= index for cell_id, index, _ in CASES.values()
    ):
        raise ValueError("Les figures Grad-CAM doivent être enregistrées dans les sorties du notebook 07.")
    return figures


def interpretabilite():
    heading("07 · Grad-CAM 2D", "Comprendre les décisions du ResNet-18")
    reperes(
        ("Régions du scalogramme", "Repérer les zones qui soutiennent le score de chaque classe pour le ResNet-18 augmenté."),
        ("Analyse des erreurs", "Examiner les battements mal classés pour comprendre ce qui a pu orienter la décision du modèle."),
    )
    view = st.segmented_control(
        "Volet de l’interprétabilité", ["Grad-CAM 2D", "Décisions du modèle", "Classement des régions"],
        default="Grad-CAM 2D", label_visibility="collapsed", key="vue-interpretabilite",
    ) or "Grad-CAM 2D"
    if view == "Grad-CAM 2D":
        show_grad_cam()
    else:
        figures = grad_cam_figures(NOTEBOOK.read_text(encoding="utf-8"))
        if view == "Décisions du modèle":
            show_decisions(figures)
        else:
            show_regions(figures[ATLAS_CELL][0])
    sources(7)


def show_grad_cam():
    reperes(
        ("Choisir une classe cible", "Pour un battement, on choisit le score à expliquer, par exemple celui de la classe F "
         "avant le softmax."),
        ("Pondérer les cartes du réseau", "On calcule le gradient du score cible par rapport aux activations du dernier "
         "étage résiduel. Le gradient moyen en temps et en fréquence donne un poids par carte."),
        ("Superposer la carte au scalogramme", "On additionne les cartes pondérées et on garde les valeurs positives. "
         "La carte obtenue indique les régions qui soutiennent le score cible."),
    )


def show_regions(figure):
    st.subheader("Quelles régions comptent pour chaque classe ?")
    st.markdown(
        "Chaque carte moyenne regroupe **128 battements correctement classés**. "
        "Une couleur plus intense signale une région qui soutient davantage le score de la classe."
    )
    st.image(figure, width="stretch")
    reperes(
        ("La bande haute domine", "Pour chacune des cinq classes, la région la plus intense se situe entre 7,9 et 15,0 Hz."),
        ("Deux localisations dans le battement", "Dans cette bande, le maximum se situe au milieu du signal utile "
         "pour N, S et F, et au début pour V et Q. Chez S, les deux premiers tiers ont des poids voisins."),
        ("La carte F se concentre au milieu", "Dans la bande haute, le tiers central du signal utile regroupe "
         "25,7 % de l’intensité Grad-CAM pour 6,8 % des pixels de la carte."),
    )
    st.caption("La carte native de 2 × 12 situe des zones larges du scalogramme. "
               "Associer une zone à une onde ECG précise demanderait un recalage sur des annotations.")


def show_decisions(figures):
    st.subheader("Exemples pour la classe F")
    rows = list(F_EXAMPLES)
    row = st.segmented_control(
        "Battement de test", rows, default=rows[0], format_func=lambda line: f"Ligne {count(line)}",
        label_visibility="collapsed", key="ligne-grad-cam",
    ) or rows[0]
    observation, cause = F_EXAMPLES[row]
    figure, explanation = st.columns([1.8, 1], gap="large")
    figure.image(str(ROOT / "streamlit" / "figures" / f"gradcam_f_{row}.png"), width="stretch")
    with explanation.container(border=True):
        st.markdown("**Observation**")
        st.markdown(observation)
    with explanation.container(border=True):
        st.markdown("**Cause**")
        st.markdown(cause)

    st.subheader("Pourquoi le modèle se trompe-t-il ?")
    selected = st.selectbox("Erreur à examiner", list(CASES), key="cas-grad-cam")
    cell_id, index, reading = CASES[selected]
    st.image(figures[cell_id][index], width="stretch")
    st.caption("Deux cartes du même battement, l’une ciblant la classe réelle et l’autre la classe prédite. "
               "La zone grise du tracé indique le remplissage.")
    st.markdown(reading)
    st.caption("Les essais conservent le signal utile et modifient seulement le remplissage avant de recalculer "
               "le scalogramme. Ils peuvent aussi dégrader des décisions correctes.")
