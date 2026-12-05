"""Définition des modèles de référence et des architectures neuronales."""

from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

SIGNAL_REPRESENTATIONS = ("Samples", "Samples + PCA", "MiniRocket")
MINIROCKET_FEATURES = 336

MODEL_GRIDS = {
    "Logistic regression": [
        {"model__C": 0.1},
        {"model__C": 1.0},
        {"model__C": 10.0},
    ],
    "RBF SVM approximation": [
        {"model__C": 0.1, "rbf__n_components": 128},
        {"model__C": 1.0, "rbf__n_components": 128},
        {"model__C": 1.0, "rbf__n_components": 256},
    ],
    "XGBoost": [
        {"model__max_depth": 3, "model__learning_rate": 0.15, "model__n_estimators": 60},
        {"model__max_depth": 5, "model__learning_rate": 0.15, "model__n_estimators": 60},
        {"model__max_depth": 5, "model__learning_rate": 0.10, "model__n_estimators": 100},
    ],
}


def classical_pipeline(model: str, representation: str, *, seed: int, n_jobs: int) -> Pipeline:
    """Construire le pipeline d’un modèle classique dans le pli courant."""
    steps = []
    if representation == "MiniRocket":
        # Les plis externes sont déjà parallélisés. Limiter les threads de la transformation.
        steps.append(("minirocket", MiniRocket(n_kernels=MINIROCKET_FEATURES, n_jobs=1, random_state=seed)))

    if model != "XGBoost" or representation == "Samples + PCA":
        steps.append(("scale", StandardScaler()))
    if representation == "Samples + PCA":
        steps.append(("pca", PCA(n_components=30, svd_solver="randomized", random_state=seed)))

    if model == "Logistic regression":
        # Le solveur calcule la direction de Newton sans former la hessienne complète.
        estimator = LogisticRegression(solver="newton-cg", max_iter=200)
    elif model == "RBF SVM approximation":
        # Des variables de Fourier aléatoires approchent le noyau gaussien.
        steps.append(("rbf", RBFSampler(gamma="scale", random_state=seed)))
        estimator = LinearSVC(dual=False, max_iter=5000, random_state=seed)
    elif model == "XGBoost":
        estimator = XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
            random_state=seed, n_jobs=n_jobs,
        )
    else:
        raise ValueError(f"Unknown classifier: {model}.")

    return Pipeline([*steps, ("model", estimator)])
