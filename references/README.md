# Références des notebooks

Les références ci-dessous proviennent des liens cités dans les notebooks numérotés du projet. Les liens qui pointent vers plusieurs sections d’un même document sont regroupés. Les fiches décrivent les jeux de données cités.

Les pages HTML conservent le contenu de la page consultée le 10 décembre 2026. Certaines images, ressources interactives et pages liées nécessitent un accès en ligne.

## Articles et chapitre

| Référence | Fichier local | Notebooks | Source citée |
| --- | --- | --- | --- |
| de Chazal et al. (2004), *Automatic Classification of Heartbeats Using ECG Morphology and Heartbeat Interval Features* | [Notice locale](articles/2004-de-chazal-classification-ecg.md) | [01](../notebooks/01_EDA.ipynb) | [Source](https://www.tara.tcd.ie/items/ddf100f9-52e5-4772-b993-18eb190541a0) |
| Chawla et al. (2002), *SMOTE: Synthetic Minority Over-sampling Technique* | [PDF](articles/2002-chawla-smote.pdf) | [01](../notebooks/01_EDA.ipynb), [02](../notebooks/02_Preprocessing.ipynb) | [Source](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume16/chawla02a.pdf#page=8) |
| Kachuee et al. (2018), *ECG Heartbeat Classification: A Deep Transferable Representation* | [PDF](articles/2018-kachuee-ecg-heartbeat-classification.pdf) | [01](../notebooks/01_EDA.ipynb), [04](../notebooks/04_CNN_1D.ipynb) | [Source](https://arxiv.org/html/1805.00794) |
| Mousavi et Afghah (2019), *Inter- and Intra-patient ECG Heartbeat Classification for Arrhythmia Detection: A Sequence to Sequence Deep Learning Approach* | [Manuscrit complet en HTML](articles/2019-mousavi-afghah-classification-inter-intra-patient.html) | [01](../notebooks/01_EDA.ipynb) | [Source](https://pmc.ncbi.nlm.nih.gov/articles/PMC7570975/) |
| Raghu et al. (2022), *Data Augmentation for Electrocardiograms* | [PDF](articles/2022-raghu-ecg-data-augmentation.pdf) | [01](../notebooks/01_EDA.ipynb) | [Source](https://arxiv.org/abs/2204.04360) |
| Chen et Guestrin (2016), *XGBoost: A Scalable Tree Boosting System* | [PDF](articles/2016-chen-guestrin-xgboost.pdf) | [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://arxiv.org/abs/1603.02754) |
| Dempster et al. (2021), *MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification* | [PDF](articles/2021-dempster-minirocket.pdf) | [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://arxiv.org/abs/2012.08791) |
| Wang et al. (2021), *Automatic ECG Classification Using Continuous Wavelet Transform and Convolutional Neural Network* | [PDF](articles/2021-wang-cwt-cnn-ecg.pdf) | [05](../notebooks/05_CNN_2D.ipynb) | [Source](https://www.mdpi.com/1099-4300/23/1/119#sec3dot3-entropy-23-00119) |
| He et al. (2016), *Deep Residual Learning for Image Recognition* | [PDF](articles/2016-he-deep-residual-learning.pdf) | [04](../notebooks/04_CNN_1D.ipynb), [05](../notebooks/05_CNN_2D.ipynb) | [Source](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) |
| Xie et al. (2024), *Automated identification of atrial fibrillation from single-lead ECGs using multi-branching ResNet* | [PDF](articles/2024-xie-resnet-scalogram-ecg.pdf) | [05](../notebooks/05_CNN_2D.ipynb) | [Source](https://doi.org/10.3389/fphys.2024.1362185) |
| Mishra et Ashwinkumar U M (2026), *Time–Frequency Deep Learning for High-Accuracy Arrhythmia Classification: A Wavelet-Scalogram Squeeze-and-Excitation Residual Network* | [PDF](articles/2026-mishra-wsrnet-ecg.pdf) | [05](../notebooks/05_CNN_2D.ipynb) | [Source](https://doi.org/10.70917/ijcisim-2026-2977) |
| Zaky et al. (2026), *Electrocardiogram Arrhythmia Classification with SE-ResNet: Effects of Signal Windowing and Hybrid Class Balancing* | [PDF](articles/2026-zaky-se-resnet-ecg.pdf) | [04](../notebooks/04_CNN_1D.ipynb) | [Source](https://doi.org/10.18280/isi.310906) |
| Li et al. (2026), *Physiology-guided beat-level arrhythmia classification from ECG using a CNN-transformer hybrid neural network* | [PDF](articles/2026-li-transecg-net.pdf) | [04](../notebooks/04_CNN_1D.ipynb) | [Source](https://doi.org/10.3389/fcvm.2026.1802210) |
| Noble et al. (1990), *Electrocardiography*, chapitre 33 de *Clinical Methods* | [Chapitre en HTML](articles/1990-noble-clinical-methods-electrocardiography.html) | [01](../notebooks/01_EDA.ipynb) | [Source](https://www.ncbi.nlm.nih.gov/books/NBK354/) |

## Fiches des jeux de données

| Référence | Fichier local | Notebooks | Source citée |
| --- | --- | --- | --- |
| PhysioNet, *MIT-BIH Arrhythmia Database*, v1.0.0 | [Fiche HTML](donnees/physionet-mit-bih-arrhythmia.html) | [01](../notebooks/01_EDA.ipynb) | [Source](https://physionet.org/content/mitdb/1.0.0/) |
| PhysioNet, *PTB Diagnostic ECG Database*, v1.0.0 | [Fiche HTML](donnees/physionet-ptb-diagnostic-ecg.html) | [01](../notebooks/01_EDA.ipynb) | [Source](https://physionet.org/content/ptbdb/1.0.0/) |
| Kaggle, *ECG Heartbeat Categorization Dataset* | [Fiche Markdown](donnees/kaggle-heartbeat.md) | [01](../notebooks/01_EDA.ipynb) | [Source](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |

## Documentation technique

| Référence | Fichier local | Notebooks | Source |
| --- | --- | --- | --- |
| PhysioNet, FAQ | [HTML](documentation/physionet-faq.html) | [01](../notebooks/01_EDA.ipynb) | [Source](https://archive.physionet.org/faq.shtml) |
| imbalanced-learn, *Common pitfalls and recommended practices* | [HTML](documentation/imbalanced-learn-common-pitfalls.html) | [01](../notebooks/01_EDA.ipynb), [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://imbalanced-learn.org/stable/common_pitfalls.html) |
| scikit-learn, `compute_class_weight` | [HTML](documentation/scikit-learn-class-weight.html) | [01](../notebooks/01_EDA.ipynb) | [Source](https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html) |
| NVIDIA RAPIDS, API cuML | [HTML](documentation/rapids-cuml-api.html) | [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://docs.nvidia.com/cuml/latest/api/) |
| aeon 1.6.0, API `MiniRocket` | [HTML](documentation/aeon-minirocket.html) | [03](../notebooks/03_Machine_Learning.ipynb#12-minirocket) | [Documentation aeon](https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.transformations.collection.convolution_based.MiniRocket.html) · [Implémentation d’origine](https://github.com/angus924/minirocket) |
| scikit-learn, *Nested versus non-nested cross-validation* | [HTML](documentation/scikit-learn-nested-cross-validation.html) | [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) |
| scikit-learn, prise en charge de l’Array API | [HTML](documentation/scikit-learn-array-api.html) | [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://scikit-learn.org/stable/modules/array_api.html) |
| scikit-learn, *Kernel Approximation* | [HTML](documentation/scikit-learn-kernel-approximation.html) | [03](../notebooks/03_Machine_Learning.ipynb) | [Source](https://scikit-learn.org/stable/modules/kernel_approximation.html) |
| PyTorch, guide d’installation | [HTML](documentation/pytorch-installation.html) | [03](../notebooks/03_Machine_Learning.ipynb), [04](../notebooks/04_CNN_1D.ipynb) | [Source](https://pytorch.org/get-started/locally/) |
| PyTorch, `CrossEntropyLoss` | [HTML](documentation/pytorch-cross-entropy-loss.html) | [04](../notebooks/04_CNN_1D.ipynb) | [Source](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) |
| PyWavelets, transformée en ondelettes continue et choix des échelles | [HTML](documentation/pywavelets-cwt.html) | [05](../notebooks/05_CNN_2D.ipynb) | [Source](https://pywavelets.readthedocs.io/en/stable/ref/cwt.html#choosing-the-scales-for-cwt) |

Le notebook [06](../notebooks/06_Final_Comparison.ipynb) ne contient aucun lien vers une référence externe.
