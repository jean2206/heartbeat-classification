"""Définition des modèles de référence et des architectures neuronales."""

from threading import Lock

from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

SIGNAL_REPRESENTATIONS = ("Samples", "Samples + PCA", "MiniRocket")
MINIROCKET_FEATURES = 336
_CUDA_TRAINING_LOCK = Lock()

MODEL_GRIDS = {
    "Logistic regression": [
        {"model__C": 0.1},
        {"model__C": 1.0},
        {"model__C": 10.0},
    ],
    "Random forest": [
        {"model__max_depth": 12, "model__min_samples_leaf": 2},
        {"model__max_depth": 20, "model__min_samples_leaf": 2},
        {"model__max_depth": 20, "model__min_samples_leaf": 5},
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


class CudaXGBClassifier(XGBClassifier):
    """Entraîner XGBoost sur le GPU partagé et prédire sur des tableaux NumPy."""

    def fit(self, X, y, **kwargs):
        """Réserver le GPU pendant l’ajustement, puis configurer la prédiction CPU."""
        with _CUDA_TRAINING_LOCK:
            super().fit(X, y, **kwargs)
            # Les entrées de validation restent en mémoire CPU après les transformations.
            self.get_booster().set_param({"device": "cpu"})
        return self


def representation_steps(representation: str, *, seed: int) -> list:
    """Construire les transformations communes aux classifieurs d’une représentation."""
    if representation == "MiniRocket":
        return [("minirocket", MiniRocket(n_kernels=MINIROCKET_FEATURES, n_jobs=1, random_state=seed))]
    if representation == "Samples + PCA":
        return [
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=30, svd_solver="randomized", random_state=seed)),
        ]
    return []


def classical_pipeline(
    model: str, representation: str, *, seed: int, n_jobs: int, xgb_device: str = "cpu", precomputed: bool = False,
) -> Pipeline:
    """Construire le pipeline avec les étapes qui restent à ajuster pour le pli courant."""
    steps = [] if precomputed else representation_steps(representation, seed=seed)
    if model in ("Logistic regression", "RBF SVM approximation") and representation != "Samples + PCA":
        steps.append(("scale", StandardScaler()))

    if model == "Logistic regression":
        # Le solveur calcule la direction de Newton sans former la hessienne complète.
        estimator = LogisticRegression(solver="newton-cg", max_iter=200)
    elif model == "Random forest":
        estimator = RandomForestClassifier(n_estimators=60, max_features="sqrt", n_jobs=n_jobs, random_state=seed)
    elif model == "RBF SVM approximation":
        # Des variables de Fourier aléatoires approchent le noyau gaussien.
        steps.append(("rbf", RBFSampler(gamma="scale", random_state=seed)))
        estimator = LinearSVC(dual=False, max_iter=5000, random_state=seed)
    elif model == "XGBoost":
        classifier = CudaXGBClassifier if xgb_device.startswith("cuda") else XGBClassifier
        estimator = classifier(
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
            random_state=seed, n_jobs=n_jobs, device=xgb_device,
        )
    else:
        raise ValueError(f"Unknown classifier: {model}.")

    return Pipeline([*steps, ("model", estimator)])
