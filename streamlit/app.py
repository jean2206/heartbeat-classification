"""Entrée de la soutenance Streamlit."""

import sys
from functools import partial
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cnn_views import cnn_benchmark
from demo import comparaison_test, demonstration
from donnees import REPO
from interpretabilite import interpretabilite
from parcours import augmentation, classical_benchmark, conclusion, donnees_ecg, introduction, protocole, selection_finale
from timer.streamlit_state import publish_active_tab


st.set_page_config(page_title="Soutenance ECG · Jean Bulté", page_icon="🫀", layout="wide")
style = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)
st.markdown(
    '<div class="topline"><span>Analyse ECG</span>'
    '<span>Soutenance de data science</span></div>', unsafe_allow_html=True,
)

chapters = {
    "Introduction": introduction,
    "Données": donnees_ecg,
    "Augmentation": augmentation,
    "Protocole": protocole,
    "ML classique": classical_benchmark,
    "CNN 1D": partial(cnn_benchmark, "cnn_1d"),
    "CNN 2D": partial(cnn_benchmark, "cnn_2d"),
    "Sélection": selection_finale,
    "Test": comparaison_test,
    "Interprétabilité": interpretabilite,
    "Conclusion": conclusion,
    "Démo": demonstration,
}
tabs = st.tabs(list(chapters), key="section", on_change="rerun", bind="query-params")
for tab, (chapter, render) in zip(tabs, chapters.items(), strict=True):
    if tab.open:
        publish_active_tab(chapter)
        with tab:
            try:
                render()
            except (FileNotFoundError, ValueError) as error:
                st.error(f"Cet onglet nécessite les fichiers du projet. {error}")
                st.caption("Si un fichier est stocké avec Git LFS, lancer git lfs pull depuis la racine du dépôt.")

st.markdown(f'<div class="app-footer"><a href="{REPO}">Dépôt du projet</a><span>Jean Bulté · DataScientest / Liora</span></div>',
            unsafe_allow_html=True)
