# EEG Motor Imagery BCI Pipeline

End-to-end pipeline for EEG-based Brain-Computer Interface (BCI) decoding, built on the BCI Competition IV Dataset 2a (4-class motor imagery, single subject).

## Pipeline Overview

| Notebook / Script | Description | Key Result |
|---|---|---|
| `01_preprocessing.ipynb` | MNE loading, bandpass filter, ICA artifact removal, epoching | 288 clean epochs |
| `02_CSP_classification.ipynb` | CSP feature extraction + LDA/SVM classification | LDA: 39.2%, SVM: 37.8% |
| `03_EEGNet_train.py` | EEGNet CNN classifier, trained on GPU (L40S) | **55.9% accuracy** |

## Methods

**Preprocessing**
- Bandpass filter: 1–40 Hz (FIR)
- Notch filter: 50 Hz (power line noise)
- ICA artifact removal: EOG components identified and removed via MNE
- Epoching: -0.5s to +4.0s around motor imagery cue, baseline corrected

**Classical baseline: CSP + LDA/SVM**
- Common Spatial Patterns (CSP) with Tikhonov regularisation (reg=0.1)
- Linear Discriminant Analysis (LDA) and RBF-SVM classifiers
- 10-fold stratified cross-validation

**Deep learning: EEGNet**
- Compact CNN architecture (Lawhern et al. 2018) with ~8k parameters
- Depthwise separable convolutions for spatial-temporal feature learning
- Trained 300 epochs, Adam optimiser, cosine LR scheduler, L2 regularisation
- 5-fold stratified cross-validation on Imperial College HPC (GPU: L40S)

## Results

| Model | Accuracy | ± Std |
|---|---|---|
| Chance level | 25.0% | — |
| CSP + SVM | 37.8% | 0.081 |
| CSP + LDA | 39.2% | 0.097 |
| EEGNet (CNN) | **55.9%** | 0.065 |

EEGNet achieves 43% relative improvement over CSP+LDA baseline, with notably better classification of feet imagery (53% vs 18%) due to its ability to learn flexible spatial filters across all channels.

## Requirements

```bash
conda create -n eeg python=3.11
pip install mne numpy scipy matplotlib seaborn pandas scikit-learn torch torchvision ipykernel
```

## Dataset

BCI Competition IV Dataset 2a — 4-class motor imagery EEG (left hand, right hand, feet, tongue), 22 EEG channels + 3 EOG, 250 Hz, 9 subjects. Only subject A01 used here.

Download: https://bnci-horizon-2020.eu/database/data-sets/001-2014/

## References

- Lawhern et al. (2018). EEGNet: A Compact Convolutional Neural Network for EEG-based Brain-Computer Interfaces. *Journal of Neural Engineering*.
- Tangermann et al. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*.
