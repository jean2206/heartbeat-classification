"""Lecture des cartes Grad-CAM et des erreurs du modèle retenu."""

import base64
import json

import streamlit as st

from donnees import ROOT
from parcours import heading, reperes, sources


NOTEBOOK = ROOT / "notebooks" / "07_Interpretability.ipynb"
ATLAS_CELL = "cartes-moyennes-par-classe"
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
    heading("07 · Grad-CAM 2D", "Comprendre les décisions du ResNet-18",
            "Quelles régions du scalogramme soutiennent les décisions du modèle augmenté ? "
            "Que peut-on expliquer quand il se trompe ?")
    figures = grad_cam_figures(NOTEBOOK.read_text(encoding="utf-8"))

    st.subheader("Quelles régions comptent pour chaque classe ?")
    st.markdown(
        "Chaque carte moyenne regroupe **128 battements correctement classés**. "
        "Une couleur plus intense signale une région qui soutient davantage le score de la classe."
    )
    st.image(figures[ATLAS_CELL][0], width="stretch")
    reperes(
        ("Grad-CAM · 7,9–15,0 Hz", "La région dominante se situe au milieu du signal utile "
         "pour N, S et F, et au début pour V et Q."),
        ("Vérification par masquage", "Pour S, masquer le milieu de cette bande réduit le plus le score. "
         "Pour F, le score baisse davantage quand on masque le début."),
    )
    st.caption("La carte native de 2 × 12 situe des zones larges du scalogramme. "
               "Associer une zone à une onde ECG précise demanderait un recalage sur des annotations.")

    st.subheader("Pourquoi le modèle se trompe-t-il ?")
    selected = st.selectbox("Erreur à examiner", list(CASES), key="cas-grad-cam")
    cell_id, index, reading = CASES[selected]
    st.image(figures[cell_id][index], width="stretch")
    st.caption("Deux cartes du même battement, l’une ciblant la classe réelle et l’autre la classe prédite. "
               "La zone grise du tracé indique le remplissage.")
    st.markdown(reading)
    st.caption("Les essais conservent le signal utile et modifient seulement le remplissage avant de recalculer "
               "le scalogramme. Ils peuvent aussi dégrader des décisions correctes.")
    sources(7)
