# ECG Heartbeat Categorization Dataset

Fiche Kaggle publiée par Shayan Fazeli, version 1. [Page du jeu de données](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) · [API Kaggle](https://www.kaggle.com/api/v1/datasets/view/shayanfazeli/heartbeat).

## Abstract

This dataset is composed of two collections of heartbeat signals derived from two famous datasets in heartbeat classification, [the MIT-BIH Arrhythmia Dataset](https://www.physionet.org/physiobank/database/mitdb/) and [The PTB Diagnostic ECG Database](https://www.physionet.org/physiobank/database/ptbdb/). The number of samples in both collections is large enough for training a deep neural network.

This dataset has been used in exploring heartbeat classification using deep neural network architectures, and observing some of the capabilities of transfer learning on it. The signals correspond to electrocardiogram (ECG) shapes of heartbeats for the normal case and the cases affected by different arrhythmias and myocardial infarction. These signals are preprocessed and segmented, with each segment corresponding to a heartbeat.

## Content

### Arrhythmia Dataset
<ul>
    <li> Number of Samples: 109446</li>
    <li> Number of Categories: 5</li>
    <li> Sampling Frequency: 125Hz</li>
    <li> Data Source: Physionet's MIT-BIH Arrhythmia Dataset</li>
    <li> Classes: ['N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4]</li>
</ul>

### The PTB Diagnostic ECG Database
<ul>
    <li> Number of Samples: 14552</li>
    <li> Number of Categories: 2</li>
    <li> Sampling Frequency: 125Hz</li>
    <li> Data Source: Physionet's PTB Diagnostic Database</li>
</ul>


**Remark**: *All the samples are cropped, downsampled and padded with zeroes if necessary to the fixed dimension of 188*.

## Data Files

This dataset consists of a series of CSV files. Each of these CSV files contain a matrix, with each row representing an example in that portion of the dataset. The final element of each row denotes the class to which that example belongs.

## Acknowledgements

Mohammad Kachuee, Shayan Fazeli, and Majid Sarrafzadeh. "ECG Heartbeat Classification: A Deep Transferable Representation." [*arXiv preprint arXiv:1805.00794 (2018)*](https://arxiv.org/abs/1805.00794).

# Inspiration

Can you identify myocardial infarction?
