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
- `notebooks/` contient les six canevas de travail, de l’exploration à la comparaison finale.
- `notebooks/references/` regroupe les notebooks d’origine, qui utilisent leurs chemins de données Kaggle.
- `scripts/` contient les modules prévus pour le code partagé entre les notebooks.
- `models/`, `results/` et `visualizations/` accueillent les modèles entraînés, les métriques et les figures.
- `reports/` contient les documents de référence et les livrables du projet.
