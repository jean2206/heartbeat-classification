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


@st.cache_data(show_spinner=False)
def grad_cam_atlas(notebook_source):
    cells = json.loads(notebook_source)["cells"]
    atlas = next((cell for cell in cells if cell.get("id") == ATLAS_CELL), {})
    for output in atlas.get("outputs", []):
        image = output.get("data", {}).get("image/png")
        if image:
            return base64.b64decode("".join(image))
    raise ValueError("Les cartes Grad-CAM moyennes doivent être enregistrées dans les sorties du notebook 07.")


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
    elif view == "Décisions du modèle":
        show_decisions()
    else:
        show_regions(grad_cam_atlas(NOTEBOOK.read_text(encoding="utf-8")))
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
    reperes(
        ("128 battements correctement classés", "Les cartes Grad-CAM sont moyennées séparément pour chaque classe."),
        ("Lecture des couleurs", "Une couleur plus intense signale une région qui soutient davantage le score de la classe."),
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


def show_decisions():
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
