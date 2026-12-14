# ECG-Heartbeat

Projet de classification de battements cardiaques à partir de signaux ECG.

## Installation

Exécuter ces commandes sous PowerShell depuis la racine du dépôt.

```powershell
git lfs install --local
git lfs pull
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m jupyterlab
```

Les notebooks 04 et 05 utilisent PyTorch avec CUDA. La commande de vérification doit afficher `True` pour la disponibilité du GPU. [Installation de PyTorch sous Windows](https://pytorch.org/get-started/locally/)

## Organisation

- `datasets/` contient les quatre CSV MIT-BIH et PTBDB suivis avec Git LFS.
- `notebooks/` contient les sept notebooks de travail, de l’exploration à l’interprétabilité des modèles retenus.
- `references/` rassemble les articles, les fiches de données et la documentation cités dans les notebooks.
- `scripts/` contient les modules prévus pour le code partagé entre les notebooks.
- `models/f1_macro/` regroupe les modèles par famille dans `classical/`, `cnn_1d/` et `cnn_2d/`. Le modèle retenu au F2 est dans `models/f2_s_f/`.
- `results/` reprend les trois dossiers par famille. `results/comparison/` rassemble les comparaisons entre familles et les prédictions des cinq finalistes au F3(S,F).
- `visualizations/` contient les autres figures du projet.
- `reports/` contient le rapport, ses figures et ses exports LaTeX et PDF.
- `streamlit/` contient l’application et le discours de soutenance. [Installation et répétition](streamlit/README.md)

## Export LaTeX du rapport

Avec Pandoc et XeLaTeX, lancer l’export sous PowerShell depuis la racine.

```powershell
powershell -ExecutionPolicy Bypass -File reports/latex/export.ps1
```

Le rapport est édité dans le fichier Markdown. La commande génère le `.tex` et les fichiers de compilation dans `reports/latex/`, puis publie le PDF dans `reports/pdf/`. L’option `-TexOnly` produit le `.tex` seul. L’option `-LocalLinks` lie les fichiers locaux du projet pour vérifier un export avant publication. Le nom, la cohorte et la date sont définis dans les paramètres de la page de garde. Les options `-Author` et `-Date` permettent de remplacer les valeurs de l’auteur et de la date pour un export. [Source du rapport](reports/heartbeat_classification.md) · [Paramètres de la page de garde](reports/latex/cover.yaml)
