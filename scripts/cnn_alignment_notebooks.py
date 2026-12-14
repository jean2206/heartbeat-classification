"""Présenter les benchmarks CNN 1D et 2D selon la même structure."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .cnn import CNN_ARCHITECTURES
from .cnn_1d_test_comparison import PREDICTIONS_NAME as TEST_1D, load_test_predictions
from .eda import EDA_PLOT_STYLE
from .evaluation import STRATEGIES, BenchmarkResult, _load_checkpoint, macro_f1
from .f2_notebooks import _format, _label, _render_cell, _set_text, _write_notebook
from .f2_protocol import OUTER_SPLITS, SEED
from .fbeta_analysis import fbeta_curves, leading_zones, mean_fbeta
from .notebook_display import FBETA_LABEL, LABELS, f1_history_frame, figure_image, test_scores
from .resnet18_f1_alignment import F1_CURVES, F1_MODELS
from .resnet18_final import CRITERION, MODEL_SELECTION, REFERENCES
from .resnet18_study import MODEL_NAME as RESNET
from .run_f2_experiment import load_training
from .selection import CONFIGURATION_COLUMNS, FALSE_ALERTS, MEAN_F2


COMPACT = "CNN 2D compact"
COMPACT_CURVES = "cnn_2d_compact_f1_learning_curves.csv"
MODELS_2D = (COMPACT, RESNET)
ARTIFACT_COLUMNS = ["Model", "Strategy", "mean_f1", "Epochs", "Model file"]
LEARNING_TEXT = """
### 4.1 Courbes d’apprentissage et époques retenues

La figure montre le **premier pli interne du premier tour externe** pour les six configurations.
Les colonnes correspondent aux stratégies. Pour chaque architecture, la première ligne trace l’entropie
croisée et la seconde le F1(all). Les tirets représentent l’entraînement et les traits pleins la validation
interne. Le trait vertical indique l’époque du meilleur F1(all) de validation sur ce pli.
Avec la pondération, les poids de classe s’appliquent à l’entropie croisée d’entraînement. La validation
conserve la même entropie croisée non pondérée pour les trois stratégies.

Le tableau indique, pour chaque pli externe, la durée de réajustement fixée par la médiane des trois
meilleures époques internes. Cette durée peut différer de l’époque repérée sur la figure.
"""
VALIDATION_TEXT = """
## 5. Comparaison en validation externe

### 5.1 Comparaison globale au F1 macro

Le tableau présente les cinq premières configurations selon le **F1(all) moyen** sur les cinq plis
externes. L’écart-type et l’exactitude moyenne décrivent ces mêmes plis. Les rappels de S et F et les
métriques par classe reposent sur les prédictions hors pli regroupées. Dans les matrices, le compact
occupe la première ligne. Les colonnes présentent les données d’origine, la pondération et l’augmentation.
La diagonale donne le rappel par classe réelle.
"""


def _read_1d_checkpoints(directory, labels):
    expected = pd.read_csv(directory / "cnn_1d_benchmark_folds.csv").set_index(["Fold", "Model", "Strategy"])
    splitter = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    folders = sorted((directory / ".cnn_1d_checkpoints").iterdir(), key=lambda path: path.stat().st_mtime, reverse=True)
    for folder in folders:
        rows, predictions = [], {}
        for fold, (_, valid) in enumerate(splitter.split(labels, labels), 1):
            for strategy in STRATEGIES:
                for model in CNN_ARCHITECTURES:
                    key = (model, "Samples", strategy)
                    stem = model.lower().replace(" ", "-")
                    record = _load_checkpoint(folder / f"{fold}-{strategy}-{stem}.json", len(valid))
                    if record is None:
                        continue
                    row, predicted = record
                    reference = expected.loc[(fold, model, strategy)]
                    if row["Epochs"] != reference["Epochs"] or not np.isclose(
                        macro_f1(labels[valid], predicted), reference["Outer F1 macro"], rtol=0, atol=1e-12,
                    ):
                        continue
                    predictions.setdefault(key, np.empty(len(labels), dtype=np.int8))[valid] = predicted
                    rows.append(row)
        if len(rows) == len(expected):
            return BenchmarkResult(pd.DataFrame(rows), predictions)
    raise ValueError("Les sauvegardes 1D ne reproduisent pas les résultats du benchmark archivé.")


def compact_curves(results):
    directory = results / "cnn_2d"
    destination = directory / COMPACT_CURVES
    if destination.is_file():
        return pd.read_csv(destination)

    with np.load(directory / "cnn_2d_benchmark_predictions.npz", allow_pickle=False) as archive:
        labels = archive["labels"]
        predictions = dict(zip(map(tuple, archive["configurations"]), archive["predictions"], strict=True))
    splitter = StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=SEED)
    _, valid = next(splitter.split(labels, labels))
    expected = pd.read_csv(directory / "cnn_2d_benchmark_folds.csv").query("Model == 'CNN 2D' and Fold == 1")
    epochs = expected.set_index("Strategy")["Epochs"]
    frames = []
    for strategy in STRATEGIES:
        paths = ((directory / ".cnn_2d_checkpoints").glob("*/1.json") if strategy == "Original" else
                 (directory / ".cnn_2d_study_checkpoints").glob(f"*/cnn-2d/{strategy}/1/outer.json"))
        for path in paths:
            record = _load_checkpoint(path, len(valid))
            if record is None:
                continue
            row, predicted = record
            if row["Epochs"] == epochs.at[strategy] and np.array_equal(
                predicted, predictions["CNN 2D", "CWT scalogram", strategy][valid],
            ):
                frames.append(f1_history_frame(row["Inner histories"][0]).assign(Model=COMPACT, Strategy=strategy))
                break
        else:
            raise ValueError(f"Courbes internes du compact introuvables pour la stratégie {strategy}.")
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(destination, index=False)
    return result


def cnn_2d_artifacts(results):
    directory = results / "cnn_2d"
    compact = pd.read_csv(directory / "cnn_2d_model_selection.csv").query("Model == 'CNN 2D'").assign(Model=COMPACT)
    references = pd.read_csv(directory / MODEL_SELECTION)
    original_model = REFERENCES["F1 macro"][1]
    original = references.loc[references["Model file"].eq(original_model)]
    if original.empty:
        import torch

        saved = torch.load(results.parent / original_model, map_location="cpu", weights_only=True)
        original = pd.DataFrame([saved["reference"]])
    resnet = pd.concat([original, pd.read_csv(directory / F1_MODELS)], ignore_index=True)
    benchmark = pd.read_csv(directory / "resnet18_validation_summary.csv")
    validation = benchmark.loc[benchmark["Réglage"].eq("F1 macro"), ["Model", "Strategy", "mean_f1"]]
    artifacts = pd.concat([compact, resnet], ignore_index=True)
    artifacts = artifacts.drop(columns="mean_f1").merge(validation, on=["Model", "Strategy"], validate="one_to_one")
    if len(artifacts) != len(MODELS_2D) * len(STRATEGIES):
        raise ValueError("Le rapport doit contenir les six configurations du benchmark 2D.")
    return artifacts, references.loc[references[CRITERION].eq("F2")]


def update_f1_test_reference(root, scores):
    """Évaluer une nouvelle référence 2D uniquement si le classement en validation la retient."""
    from .cnn_1d_test_comparison import load_test_predictions, save_test_predictions
    from .cnn_2d import CWT_SETTINGS, predict_cnn_2d, to_scalograms
    from .f2_protocol import BATCH_SIZE, CPU_THREADS
    from .preprocessing import LABEL_COLUMN, SAMPLE_COLUMNS, load_heartbeat_csv
    from .resnet18_final import PREDICTIONS_NAME, load_resnet18

    results = root / "results"
    report_path = results / "cnn_2d" / MODEL_SELECTION
    report = pd.read_csv(report_path)
    f1 = scores.loc[scores["Réglage"].eq("F1 macro")]
    winner = f1.loc[f1["mean_f1"].idxmax()]
    old = report.loc[report[CRITERION].eq("F1 macro")].iloc[0]
    if tuple(old[CONFIGURATION_COLUMNS]) == tuple(winner[CONFIGURATION_COLUMNS]):
        return

    artifacts, _ = cnn_2d_artifacts(results)
    artifact = artifacts.loc[artifacts[CONFIGURATION_COLUMNS].eq(winner[CONFIGURATION_COLUMNS]).all(axis=1)].iloc[0]
    archive_path = results / "comparison" / PREDICTIONS_NAME
    candidates, labels, predictions = load_test_predictions(archive_path)
    index = candidates.index[candidates[CRITERION].eq("F1 macro") & candidates["Representation"].eq("CWT scalogram")].item()
    model_path = artifact["Model file"]
    if candidates.at[index, "Model file"] != model_path:
        import torch
        from threadpoolctl import threadpool_limits

        data = load_heartbeat_csv(root / "datasets/mitbih_test.csv")
        np.testing.assert_array_equal(labels, data[LABEL_COLUMN].to_numpy(dtype=np.int8))
        device = torch.device("cuda")
        model, settings = load_resnet18(root / model_path, device=device)
        if settings != CWT_SETTINGS:
            raise ValueError("La CWT du modèle ne correspond pas au protocole de test.")
        with threadpool_limits(limits=CPU_THREADS), torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported(),
        ):
            predictions[index] = predict_cnn_2d(model, to_scalograms(data[SAMPLE_COLUMNS].to_numpy(dtype=np.float32),
                                                                   **settings), batch_size=BATCH_SIZE)
        candidates.loc[index, CONFIGURATION_COLUMNS + ["Model file"]] = artifact[CONFIGURATION_COLUMNS + ["Model file"]]
        save_test_predictions(archive_path, candidates, labels, predictions)
    updated = (winner.drop(labels="Réglage").to_dict() | {CRITERION: "F1 macro", "Model file": model_path,
               "Epochs": artifact["Epochs"], "Internal tuning F2": None})
    pd.DataFrame([updated, *report.loc[report[CRITERION].eq("F2")].to_dict("records")]).to_csv(report_path, index=False)


def artifact_tables(baselines, targeted):
    from .notebook_display import result_table

    order = baselines["Model"].isin(["Residual CNN 1D", RESNET]).astype(int)
    baselines = baselines.assign(
        Architecture=order, Order=baselines["Strategy"].map({name: i for i, name in enumerate(STRATEGIES)}),
    ).sort_values(["Architecture", "Order"])
    return result_table(baselines[ARTIFACT_COLUMNS].reset_index(drop=True)), result_table(
        targeted[[*ARTIFACT_COLUMNS[:3], MEAN_F2, *ARTIFACT_COLUMNS[3:]]].reset_index(drop=True),
    )


def set_cnn_test_cells(cells, archive, models, *, family):
    _set_text(cells["test-protocole"], f"""
## 7. Évaluation au test des {family}

Les deux configurations de cette famille, retenues en validation au **F1(all)** et au **F2(S,F)**,
sont évaluées sur les **21 892 battements** de `mitbih_test.csv`. Le tableau donne les deux scores
pour chaque configuration, ainsi que le rappel et la précision de S et F. Les fausses alertes comptent
les N prédits S ou F pour 1 000 N. Les matrices sont normalisées par classe réelle et utilisent
une échelle de couleur commune.
[Comparaison des familles au test](06_Final_Comparison.ipynb#51-comparaison-des-trois-familles-au-test)
""")
    _set_text(cells["test-final"], f"""
from IPython.display import Markdown
from scripts.cnn_1d_test_comparison import load_test_predictions
from scripts.notebook_display import test_comparison_outputs

archive = results_dir / "comparison" / {archive.name!r}
if archive.is_file():
    candidates, test_labels, predictions = load_test_predictions(archive)
    mask = candidates["Model"].isin({tuple(models)!r})
    display(*test_comparison_outputs(candidates.loc[mask], test_labels, predictions[mask]))
else:
    display(Markdown("Les résultats seront affichés après l’évaluation des deux références."))
""")
    reading = ["### 7.1 Lecture des résultats"]
    if archive.is_file():
        candidates, labels, predictions = load_test_predictions(archive)
        mask = candidates["Model"].isin(models)
        summary = test_scores(candidates.loc[mask], labels, predictions[mask]).set_index(CRITERION)
        for criterion in ("F1 macro", "F2"):
            row = summary.loc[criterion]
            reading.append(
                f"**Référence sélectionnée au {LABELS[criterion]}.** Avec la stratégie « {LABELS[row['Strategy']]} », "
                f"le modèle obtient **{_format(row['F1 macro'])} au F1(all)** et **{_format(row[MEAN_F2])} au F2(S,F)**. "
                f"Il rappelle **{_format(row['Recall S'], 1, True)}** des S et **{_format(row['Recall F'], 1, True)}** des F, "
                f"avec **{_format(row[FALSE_ALERTS], 1)}** fausses alertes pour 1 000 N."
            )
    _set_text(cells["interpretation-test"], "\n\n".join(reading))


def update_1d(root):
    path = root / "notebooks/04_CNN_1D.ipynb"
    notebook = json.loads(path.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    results = root / "results"
    has_display = "f1_learning_figure" in "".join(cells["courbes-entrainement"]["source"])
    if has_display and not (results / "cnn_1d/.cnn_1d_checkpoints").is_dir():
        return
    _, labels = load_training(root)
    benchmark = _read_1d_checkpoints(results / "cnn_1d", labels)
    title = cells["titre"]
    introduction, _, details = "".join(title["source"]).partition("\n\nUne **convolution 1D**")
    heading = introduction.split("\n\n", 2)[:2]
    _set_text(title, "\n\n".join(heading) + "\n\n" +
              "Le CNN 1D apprend ses filtres et son classifieur à partir du signal ECG. "
              "L’étude examine l’effet de l’architecture et du rééquilibrage sur les cinq classes, "
              "avec une attention particulière au rappel de S et F.\n\nUne **convolution 1D**" + details)
    _set_text(cells["donnees-protocole"], "".join(cells["donnees-protocole"]["source"]).replace(
        "La section 7 présente l’évaluation au test du résiduel entraîné sur données d’origine.",
        "La section 7 présente l’évaluation au test des références choisies en validation au F1(all) et au F2(S,F).",
    ))
    _set_text(cells["chroniques"], LEARNING_TEXT)
    _set_text(cells["courbes-entrainement"], """
from scripts.notebook_display import f1_epoch_table, f1_history_frame, f1_learning_figure, figure_image

folds = cnn_benchmark.folds
first_fold = folds.loc[folds["Fold"].eq(1)]
history = pd.concat([
    f1_history_frame(row["Inner histories"][0]).assign(Model=row["Model"], Strategy=row["Strategy"])
    for _, row in first_fold.iterrows()
], ignore_index=True)
figure = f1_learning_figure(history, tuple(CNN_ARCHITECTURES))
figure.savefig(results_dir / "cnn_1d" / "cnn_1d_learning_curves.png", dpi=150, bbox_inches="tight")
display(figure_image(figure), f1_epoch_table(folds, tuple(CNN_ARCHITECTURES)))
""")
    _set_text(cells["validation-resultats"], VALIDATION_TEXT +
              "\n[Classement complet](../results/cnn_1d/cnn_1d_benchmark_summary.csv)")
    _set_text(cells["comparaison-validation"], """
from scripts.notebook_display import f1_validation_outputs, validation_per_class

cnn_summary = cnn_benchmark.folds.groupby(["Model", "Strategy"], sort=False).agg(
    mean_f1=("Outer F1 macro", "mean"),
    std_f1=("Outer F1 macro", "std"),
    mean_accuracy=("Outer accuracy", "mean"),
    mean_fit_seconds=("Fit (s)", "mean"),
    mean_training_seconds=("Training (s)", "mean"),
    median_epochs=("Epochs", "median"),
).sort_values("mean_f1", ascending=False, kind="stable")

validation_predictions = {(model, strategy): cnn_benchmark.predictions[model, "Samples", strategy]
                          for model in CNN_ARCHITECTURES for strategy in STRATEGIES}
cnn_per_class = validation_per_class(y_train, validation_predictions)
recalls = cnn_per_class["Recall"].unstack("Class")[["S", "F"]].add_prefix("Recall ")
cnn_summary = cnn_summary.join(recalls)
display(*f1_validation_outputs(cnn_summary.reset_index(), y_train, validation_predictions))

cnn_summary.to_csv(results_dir / "cnn_1d" / "cnn_1d_benchmark_summary.csv")
cnn_benchmark.folds.drop(columns="Inner histories").to_csv(results_dir / "cnn_1d" / "cnn_1d_benchmark_folds.csv", index=False)
cnn_per_class.to_csv(results_dir / "cnn_1d" / "cnn_1d_validation_per_class.csv")
""")
    reading = cells["interpretation-validation"]
    _set_text(reading, "".join(reading["source"]).replace(
        " Le résiduel sur données d’origine dépasse également le **0,890** obtenu en validation par XGBoost "
        "avec MiniRocket dans le notebook 03.", "",
    ))
    set_cnn_test_cells(cells, results / "comparison" / TEST_1D, CNN_ARCHITECTURES, family="CNN 1D")
    summary = cells["synthese"]
    _set_text(summary, "".join(summary["source"]).replace(
        " À stratégie identique, il gagne **3,2 points de F1 macro en validation** et **2,5 points sur le jeu de test** "
        "par rapport à XGBoost avec MiniRocket.", " Il obtient **0,923 au F1(all) en validation** et **0,901 au test**.",
    ))
    cell = cells["rechargement-cnn-1d"]
    _set_text(cells["description-rechargement-cnn-1d"], """
Les deux tableaux récapitulent les six fichiers du benchmark au F1(all) et le fichier de la référence
au F2(S,F). La cellule recharge les deux références choisies en validation et comparées au test en section 7.
""")
    _set_text(cell, """
from IPython.display import Markdown
from scripts.cnn import load_cnn_1d
from scripts.cnn_alignment_notebooks import artifact_tables

baselines = pd.read_csv(artifact_report_path)
targeted = pd.read_csv(results_dir / "comparison" / "f2_final_selection.csv")
display(*artifact_tables(baselines, targeted))

references = (baselines.loc[baselines["mean_f1"].idxmax(), "Model file"], targeted.iloc[0]["Model file"])
for model_file in references:
    reference_model = load_cnn_1d(root / model_file)
    display(Markdown(f"Modèle rechargé · `{model_file}`"))
""")
    scope = {"cnn_benchmark": benchmark, "CNN_ARCHITECTURES": CNN_ARCHITECTURES, "STRATEGIES": STRATEGIES,
             "root": root, "y_train": labels,
             "artifact_report_path": results / "cnn_1d/cnn_1d_model_selection.csv"}
    for cell_id in ("courbes-entrainement", "comparaison-validation", "rechargement-cnn-1d", "test-final"):
        _render_cell(cells[cell_id], results, **scope)
    _write_notebook(path, notebook)


def _curves_interpretation(trace):
    selected = trace.loc[trace["Selected"]].set_index(["Model", "Strategy"])
    paragraphs = []
    for strategy in STRATEGIES:
        compact = selected.loc[(COMPACT, strategy)]
        resnet = selected.loc[(RESNET, strategy)]
        series = trace.loc[trace["Model"].eq(RESNET) & trace["Strategy"].eq(strategy)].sort_values("Epoch")
        end = series.iloc[-1]
        if end["Epoch"] > resnet["Epoch"] and end["Train F1"] > resnet["Train F1"]:
            after = (f" À la dernière époque ({int(end['Epoch'])}), le F1(all) d’entraînement a progressé et celui "
                     f"de validation est revenu à **{_format(end['Validation F1'])}**.")
        else:
            after = f" Le rejeu du ResNet-18 s’étend sur **{int(end['Epoch'])} époques**."
        paragraphs.append(
            f"**{LABELS[strategy]}.** Sur ce pli interne, le meilleur F1(all) du compact vaut "
            f"**{_format(compact['Validation F1'])}** à l’époque **{int(compact['Epoch'])}**. "
            f"Le ResNet-18 atteint **{_format(resnet['Validation F1'])}** à l’époque **{int(resnet['Epoch'])}**.{after}"
        )
    lengths = trace.groupby(["Model", "Strategy"])["Epoch"].max()
    return "\n\n".join([
        "#### Interprétation des courbes", *paragraphs,
        "Les pertes de validation du ResNet-18 fluctuent davantage avec la pondération sur ce pli. "
        "Le poids accru des classes rares peut rendre les mises à jour plus sensibles à la composition des lots. "
        f"Avec augmentation, le compact s’arrête après **{lengths.at[COMPACT, 'uniform']} époques**, "
        f"contre **{lengths.at[COMPACT, 'Original']}** sur données d’origine. Le ResNet-18 s’arrête après "
        f"**{lengths.at[RESNET, 'uniform']} époques** avec augmentation et **{lengths.at[RESNET, 'Original']}** "
        "sur données d’origine. Une époque augmentée parcourt davantage de battements. Les performances de "
        "généralisation se jugent sur les cinq plis externes en section 5.1.",
    ])


def _validation_interpretation(scores):
    indexed = scores.loc[scores["Réglage"].eq("F1 macro")].set_index(["Model", "Strategy"])
    compact = indexed.loc[(COMPACT, "Original")]
    resnet = indexed.loc[(RESNET, "Original")]
    best = indexed.reset_index().sort_values("mean_f1", ascending=False).iloc[0]
    lines = [
        "#### Interprétation",
        f"**Effet de l’architecture.** Sur données d’origine, le F1(all) moyen passe de "
        f"**{_format(compact['mean_f1'])}** pour le compact à **{_format(resnet['mean_f1'])}** pour le ResNet-18. "
        f"Le rappel de S passe de **{_format(compact['Recall S'], 1, True)}** à "
        f"**{_format(resnet['Recall S'], 1, True)}**, et celui de F de **{_format(compact['Recall F'], 1, True)}** "
        f"à **{_format(resnet['Recall F'], 1, True)}**. **{best['Model']} · {LABELS[best['Strategy']]}** arrive en tête "
        f"du benchmark avec **{_format(best['mean_f1'])}**.",
    ]
    for strategy in ("Weighted", "uniform"):
        row = indexed.loc[(RESNET, strategy)]
        lines.append(f"**{LABELS[strategy]}.** Le ResNet-18 obtient un F1(all) de **{_format(row['mean_f1'])}**. "
                     f"Il rappelle **{_format(row['Recall S'], 1, True)}** des S et **{_format(row['Recall F'], 1, True)}** "
                     f"des F, avec des précisions de **{_format(row['Precision S'], 1, True)}** et "
                     f"**{_format(row['Precision F'], 1, True)}** et **{_format(row[FALSE_ALERTS], 1)}** "
                     "fausses alertes pour 1 000 N.")
    weighted = indexed.loc[(RESNET, "Weighted")]
    lines.append(f"**Variabilité entre plis.** L’écart-type du F1(all) du ResNet-18 atteint "
                 f"**{_format(weighted['std_f1'])}** avec pondération, contre **{_format(resnet['std_f1'])}** "
                 "sur données d’origine. Ce résultat porte sur les cinq plis de battements.")
    return "\n\n".join(lines)


def update_2d_cells(cells, results, scores):
    directory = results / "cnn_2d"
    if not ((directory / F1_CURVES).is_file() and (directory / F1_MODELS).is_file()):
        return
    compact = compact_curves(results)
    traces = pd.read_csv(directory / F1_CURVES).assign(Model=RESNET)
    title = cells["titre"]
    _set_text(title, "".join(title["source"]).replace(
        "scalogrammes ECG**. Les données d’origine et l’augmentation constituent les deux stratégies\n"
        "d’apprentissage. La section 5.3 rapproche les deux modèles sur les mêmes partitions.",
        "scalogrammes ECG**. Le benchmark combine les données d’origine, la pondération et l’augmentation.\n"
        "La section 5.3 approfondit le réglage du ResNet-18 sur données d’origine et avec augmentation.",
    ))
    _set_text(cells["donnees-protocole"], "".join(cells["donnees-protocole"]["source"]).replace(
        "Le protocole compare les **données d’origine** et l’**augmentation**.",
        "Le benchmark compare les **données d’origine**, la **pondération des classes** et l’**augmentation**.\n"
        "Pour la pondération, les poids sont calculés d’après les effectifs de la partition d’apprentissage.",
    ))
    _set_text(cells["entrainement-protocole"], "".join(cells["entrainement-protocole"]["source"]).replace(
        "**deux architectures et deux stratégies**", "**deux architectures et trois stratégies**",
    ).replace("[Entraînement avec augmentation](../scripts/resnet18_augmented_study.py)",
              "[Entraînement avec augmentation](../scripts/resnet18_augmented_study.py) ·\n"
              "[Entraînement avec pondération](../scripts/resnet18_f1_alignment.py)"))
    _set_text(cells["chroniques"], LEARNING_TEXT +
              "\n[Courbes du compact](../results/cnn_2d/cnn_2d_compact_f1_learning_curves.csv) · "
              "[Courbes du ResNet-18](../results/cnn_2d/resnet18_f1_learning_curves.csv)")
    _set_text(cells["courbes-entrainement"], """
from scripts.cnn_alignment_notebooks import COMPACT_CURVES, MODELS_2D
from scripts.notebook_display import f1_epoch_table, f1_learning_figure, figure_image
from scripts.resnet18_f1_alignment import F1_CURVES

history = pd.concat([
    pd.read_csv(study_directory / COMPACT_CURVES),
    pd.read_csv(study_directory / F1_CURVES).assign(Model=MODELS_2D[1]),
], ignore_index=True)
figure = f1_learning_figure(history, MODELS_2D)
figure.savefig(study_directory / "cnn_2d_f1_learning_curves.png", dpi=150, bbox_inches="tight")
display(figure_image(figure), f1_epoch_table(resnet_folds.loc[resnet_folds["Réglage"].eq("F1 macro")], MODELS_2D))
""")
    _set_text(cells["interpretation-courbes"], _curves_interpretation(pd.concat([compact, traces])))
    _set_text(cells["validation-resultats"], VALIDATION_TEXT +
              "\n[Classement complet](../results/cnn_2d/resnet18_validation_summary.csv)")
    _set_text(cells["cnn-2d-strategies-results"], """
from scripts.cnn_alignment_notebooks import MODELS_2D
from scripts.evaluation import STRATEGIES
from scripts.notebook_display import f1_validation_outputs
from scripts.resnet18_report import PREDICTIONS, _read_archive

ranking_f1 = resnet_summary.loc[resnet_summary["Réglage"].eq("F1 macro")]
labels, archive = _read_archive(study_directory / PREDICTIONS)
predictions = {(model, strategy): archive[model, "CWT scalogram", strategy, "F1 macro"]
               for model in MODELS_2D for strategy in STRATEGIES}
display(*f1_validation_outputs(ranking_f1, labels, predictions))
""")
    _set_text(cells["cnn-2d-strategies-interpretation"], _validation_interpretation(scores))
    _set_text(cells["cnn-2d-models-protocole"], """
## 6. Sauvegarde et rechargement des CNN 2D

Comme dans le notebook 04, les six configurations du benchmark disposent d’un modèle ajusté sur tout
`mitbih_train.csv`. Trois plis stratifiés servent à choisir le nombre d’époques au F1(all) avec un plafond
de 20 époques et une patience de 4. La médiane des trois meilleures époques fixe le réajustement.
Pour la référence au F2(S,F), l’époque est choisie sur les prédictions internes réunies, selon la section 5.3.
Le test de la section 7 compare uniquement les configurations retenues en validation.
[Réglage du compact](../results/cnn_2d/cnn_2d_model_selection.csv) ·
[Réglage des deux références](../results/cnn_2d/resnet18_model_selection.csv) ·
[ResNet-18 pondéré et augmenté au F1(all)](../results/cnn_2d/resnet18_f1_additional_models.csv)
""")
    additional = pd.read_csv(directory / F1_MODELS).set_index("Strategy")["Epochs"]
    reading = cells["cnn-2d-models-interpretation"]
    _set_text(reading, "".join(reading["source"]) + "\n\n" +
              f"Dans le benchmark au F1(all), le ResNet-18 pondéré est réajusté pendant **{int(additional.at['Weighted'])} époques** "
              f"et le modèle augmenté pendant **{int(additional.at['uniform'])} époques**.")
    _set_text(cells["cnn-2d-rechargement-description"], """
Les deux tableaux récapitulent les six fichiers du benchmark au F1(all) et le fichier de la référence
au F2(S,F). La cellule recharge les deux références choisies en validation et comparées au test en section 7.
""")
    _set_text(cells["cnn-2d-rechargement"], """
from IPython.display import Markdown
from scripts.cnn_alignment_notebooks import artifact_tables, cnn_2d_artifacts
from scripts.resnet18_final import MODEL_SELECTION, load_resnet18

baselines, targeted = cnn_2d_artifacts(results_dir)
display(*artifact_tables(baselines, targeted))

references = pd.read_csv(results_dir / "cnn_2d" / MODEL_SELECTION)
for model_file in references["Model file"]:
    reference_model, cwt_settings = load_resnet18(results_dir.parent / model_file)
    display(Markdown(f"Modèle rechargé · `{model_file}`"))
""")


def f1_benchmark_ranking(results):
    """Classer ensemble les configurations du benchmark initial."""
    one = pd.read_csv(results / "cnn_1d/cnn_1d_benchmark_summary.csv").query("Model == 'Residual CNN 1D'")
    benchmarks = {
        "Classique": pd.read_csv(results / "classical/ml_benchmark_summary.csv"),
        "CNN 1D": one.assign(Representation="Samples"),
        "CNN 2D": pd.read_csv(results / "cnn_2d/resnet18_validation_summary.csv").query("Réglage == 'F1 macro'"),
    }
    columns = ["Famille", *CONFIGURATION_COLUMNS, "mean_f1", "std_f1", "mean_accuracy", "Recall S", "Recall F"]
    scores = pd.concat([frame.assign(Famille=family) for family, frame in benchmarks.items()], ignore_index=True)
    return scores[columns].sort_values("mean_f1", ascending=False, kind="stable", ignore_index=True)


def _initial_scores_for_candidates(results, targeted):
    directory = results / "cnn_2d"
    baseline_paths = (
        results / "classical/ml_validation_selection.csv", results / "cnn_1d/cnn_1d_validation_selection.csv",
        directory / "cnn_2d_validation_selection.csv",
    )
    frames = [pd.read_csv(path) for path in baseline_paths]
    if targeted["Model"].isin(MODELS_2D).any():
        frames.append(pd.read_csv(directory / "resnet18_validation_summary.csv").query("Réglage == 'F1 macro'"))
    baseline = pd.concat(frames, ignore_index=True)
    paired = targeted[CONFIGURATION_COLUMNS].merge(baseline, on=CONFIGURATION_COLUMNS, validate="one_to_one")
    if len(paired) != len(targeted):
        raise ValueError("Il manque une référence au F1(all) pour un des candidats au réglage ciblé.")
    return paired


def initial_candidate_ranking(results):
    """Reclasser au F2(S,F) les prédictions du benchmark réglé au F1(all)."""
    from .resnet18_report import selection_ranking

    initial = _initial_scores_for_candidates(results, selection_ranking(results))
    return initial.sort_values([MEAN_F2, FALSE_ALERTS], ascending=[False, True], ignore_index=True)


def beta_leaders(results):
    """Identifier les premiers des cinq finalistes après réglage au F2(S,F)."""
    from .resnet18_report import selection_ranking

    ordered, curves = fbeta_curves(selection_ranking(results).head(5))
    edges, leaders = leading_zones(curves)
    columns = [*CONFIGURATION_COLUMNS, "Recall S", "Recall F", FALSE_ALERTS]
    zones = ordered.loc[leaders, columns].reset_index(drop=True)
    zones.insert(0, "De (β)", np.sqrt(edges[:-1]))
    zones.insert(1, "À (β)", np.sqrt(edges[1:]))
    return zones


def top5_beta_figure(results):
    """Tracer la sensibilité des cinq finalistes au F3 après réglage au F2(S,F)."""
    from .resnet18_report import selection_ranking

    final = selection_ranking(results).head(5)
    ordered, fractions = fbeta_curves(final)
    beta = np.linspace(1, 3, 161)
    curves = dict(zip(ordered[CONFIGURATION_COLUMNS].itertuples(index=False, name=None),
                      mean_fbeta(beta**2, fractions).T, strict=True))
    with plt.rc_context(EDA_PLOT_STYLE):
        figure, axis = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
        for _, row in final.iterrows():
            key = tuple(row[CONFIGURATION_COLUMNS])
            axis.plot(beta, curves[key], label=_label(row))
        axis.axvline(2, color="#64748b", linestyle=":", linewidth=1)
        axis.set(xlabel="β", ylabel=FBETA_LABEL, xlim=(1, 3), xticks=[1, 1.5, 2, 2.5, 3])
        axis.legend(loc="upper left", bbox_to_anchor=(0, -0.21), ncols=2, fontsize=9, frameon=False)
        return figure_image(figure)


def update_final_cells(notebook, cells, results):
    directory = results / "cnn_2d"
    if not (directory / F1_MODELS).is_file():
        return
    baseline = pd.read_csv(directory / "resnet18_validation_summary.csv").query("Réglage == 'F1 macro'")
    ranking = f1_benchmark_ranking(results)
    references = ranking.drop_duplicates("Famille").set_index("Famille")
    classical, one, winner = (references.loc[family] for family in ("Classique", "CNN 1D", "CNN 2D"))
    weighted = baseline.loc[baseline["Model"].eq(RESNET) & baseline["Strategy"].eq("Weighted")].iloc[0]
    summary_id, table_id = "synthese-benchmark-cnn", "synthese-benchmark-cnn-tableau"
    summary = {"cell_type": "markdown", "id": summary_id, "metadata": {}}
    table = {"cell_type": "code", "id": table_id, "metadata": {}, "execution_count": None, "outputs": []}
    _set_text(summary, f"""
### 1.1 Classement en validation au F1(all)

Le tableau présente les cinq meilleures configurations au F1(all) parmi les {len(ranking)} comparées sur
les mêmes plis externes. Le classement réunit les 36 configurations classiques, les CNN 2D et les
configurations du CNN 1D résiduel. Les matrices de confusion suivent l’ordre du classement.
La section 3 présente la validation après réglage au F2(S,F).

Le **ResNet-18 pondéré** obtient un F1(all) de **{_format(weighted['mean_f1'])}** et un F2(S,F) de
**{_format(weighted[MEAN_F2])}**. Il rappelle **{_format(weighted['Recall S'], 1, True)}** des S et
**{_format(weighted['Recall F'], 1, True)}** des F. La précision atteint **{_format(weighted['Precision S'], 1, True)}**
pour S et **{_format(weighted['Precision F'], 1, True)}** pour F, avec **{_format(weighted[FALSE_ALERTS], 1)}**
fausses alertes pour 1 000 N.

La meilleure configuration de chaque famille utilise les données d’origine. Le **{LABELS[one['Model']]}** arrive en tête
avec **{_format(one['mean_f1'])}**, devant le **{winner['Model']}** (**{_format(winner['mean_f1'])}**) et
**{classical['Model']} avec {classical['Representation']}** (**{_format(classical['mean_f1'])}**).
[Modèles classiques](03_Machine_Learning.ipynb#52-comparaison-globale-au-f1-macro) ·
[CNN 1D](04_CNN_1D.ipynb#51-comparaison-globale-au-f1-macro) ·
[CNN 2D](05_CNN_2D.ipynb#51-comparaison-globale-au-f1-macro)
""")
    _set_text(table, """
from scripts.cnn_alignment_notebooks import f1_benchmark_ranking
from scripts.comparison_confusions import validation_ranking_figure

top5 = f1_benchmark_ranking(results_dir).head(5).copy()
top5.index = pd.RangeIndex(1, len(top5) + 1, name="Rang")
display(result_table(top5), validation_ranking_figure(results_dir, top5, tuning="F1 macro"))
""")
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] not in {summary_id, table_id}]
    at = notebook["cells"].index(cells["justification-beta-f2"])
    notebook["cells"][at:at] = [summary, table]
    _render_cell(table, results)

    _set_text(cells["justification-beta-f2"], f"""
## 2. Détection des classes S et F et reclassement au F2(S,F)

Le F1(all) accorde le même poids aux cinq classes. Des résultats élevés sur N, V et Q peuvent compenser
des rappels plus faibles sur S et F. Parmi les modèles en tête au F1(all), XGBoost avec MiniRocket
rappelle **{_format(classical['Recall S'], 1, True)}** des S et **{_format(classical['Recall F'], 1, True)}** des F.
Le meilleur CNN 1D rappelle **{_format(one['Recall S'], 1, True)}** des S et **{_format(one['Recall F'], 1, True)}** des F.
Le meilleur CNN 2D rappelle **{_format(winner['Recall S'], 1, True)}** des S et **{_format(winner['Recall F'], 1, True)}** des F.

Le **F2(S,F)** fait la moyenne des deux scores calculés pour S et F. Dans le dénominateur de chaque
score, un faux négatif pèse quatre fois un faux positif. Le rappel, la précision et les fausses alertes
pour 1 000 N restent visibles pour apprécier le compromis.
[Définition du Fβ et choix de β](03_Machine_Learning.ipynb#53-classement-orienté-vers-les-classes-s-et-f)
""")
    initial = initial_candidate_ranking(results)
    leader = initial.iloc[0]
    initial_heading = {"cell_type": "markdown", "id": "reclassement-initial-f2", "metadata": {}}
    initial_table = {"cell_type": "code", "id": "reclassement-initial-f2-resultats", "metadata": {},
                     "execution_count": None, "outputs": []}
    _set_text(initial_heading, f"""
### 2.1 Reclassement des modèles réglés au F1(all)

On calcule le F2(S,F) sur les prédictions hors pli déjà produites au premier réglage. Le tableau
présente les cinq premiers parmi les {len(initial)} candidats de la section 1. **{_label(leader)}** arrive en tête
avec **{_format(leader[MEAN_F2])}**. C’est le point de départ pour mesurer l’effet du réentraînement de la section 3.
Les matrices reprennent ce classement et les prédictions du benchmark initial.
""")
    _set_text(initial_table, """
from scripts.cnn_alignment_notebooks import initial_candidate_ranking
from scripts.comparison_confusions import validation_ranking_figure
from scripts.resnet18_report import METRIC_COLUMNS
from scripts.selection import CONFIGURATION_COLUMNS, MEAN_F2

columns = [*CONFIGURATION_COLUMNS, MEAN_F2, *(column for column in METRIC_COLUMNS if column != MEAN_F2)]
top5 = initial_candidate_ranking(results_dir)[columns].head(5)
top5.index = pd.RangeIndex(1, len(top5) + 1, name="Rang")
display(result_table(top5), validation_ranking_figure(results_dir, top5, tuning="F1 macro"))
""")
    before_ids = {initial_heading["id"], initial_table["id"]}
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] not in before_ids]
    at = notebook["cells"].index(cells["f2-comparaison-protocole"])
    notebook["cells"][at:at] = [initial_heading, initial_table]
    _render_cell(initial_table, results)

    sensitivity = {"cell_type": "markdown", "id": "sensibilite-beta-introduction", "metadata": {}}
    _set_text(sensitivity, """
### 4.1 Sensibilité du classement à β

Le graphique montre le Fβ(S,F) des cinq finalistes de la section 4.2 après réglage au F2(S,F), pour
β de 1 à 3. À β = 1, l’ordonnée correspond au F1(S,F). Le classement à β = 3 et les matrices de
confusion figurent en section 4.2.
""")
    _set_text(cells["sensibilite-beta-finalistes"], """
from scripts.cnn_alignment_notebooks import top5_beta_figure

display(top5_beta_figure(results_dir))
""")
    leaders = beta_leaders(results)
    first, last = leaders.iloc[0], leaders.iloc[-1]
    if len(leaders) == 1:
        reading = f"**{_label(first)}** occupe la première place pour toutes les valeurs de β étudiées, de 1 à 3."
    else:
        reading = (f"À β = 1, **{_label(first)}** occupe la première place. À β = 3, **{_label(last)}** est en tête. "
                   f"Sa zone commence à β ≈ **{_format(last['De (β)'])}**.")
    _set_text(cells["lecture-beta-finalistes"], reading)
    _render_cell(cells["sensibilite-beta-finalistes"], results)
    sensitivity_ids = {sensitivity["id"], "sensibilite-beta-finalistes", "lecture-beta-finalistes"}
    notebook["cells"] = [cell for cell in notebook["cells"] if cell["id"] not in sensitivity_ids]
    at = next(i for i, cell in enumerate(notebook["cells"]) if cell["id"] == "f3-classement-recapitulatif")
    notebook["cells"][at:at] = [sensitivity, cells["sensibilite-beta-finalistes"], cells["lecture-beta-finalistes"]]
