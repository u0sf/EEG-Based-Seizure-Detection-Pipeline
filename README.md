# EEG Seizure Detection using Deep Learning

A comprehensive academic project for automated epileptic seizure detection from EEG signals using the University of Bonn dataset. This project implements and compares classical machine learning baselines with deep learning approaches (1D CNN and 2D CNN) for binary classification of seizure vs. non-seizure EEG segments.

## Table of Contents

1. [Introduction](#introduction)
2. [Dataset](#dataset)
3. [Methodology](#methodology)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Results](#results)
8. [Technical Details](#technical-details)
9. [References](#references)

## Introduction

Epilepsy is a neurological disorder affecting approximately 50 million people worldwide, characterized by recurrent, unprovoked seizures. Early and accurate detection of seizures is crucial for effective treatment and patient safety. Electroencephalography (EEG) is the primary diagnostic tool for epilepsy, but manual analysis of long-term EEG recordings is time-consuming and requires specialized expertise.

This project addresses the challenge of automated seizure detection by developing machine learning models capable of identifying seizure events in single-channel EEG signals. We compare three approaches:

1. **Classical Machine Learning**: Random Forest classifier using handcrafted statistical and frequency-domain features
2. **1D Convolutional Neural Network**: Deep learning model operating directly on preprocessed time-series signals
3. **2D Convolutional Neural Network**: Deep learning model operating on spectrogram (time-frequency) representations

## Dataset

### University of Bonn EEG Dataset

The project uses the publicly available University of Bonn EEG dataset, which consists of 5 subsets (A, B, C, D, E), each containing 100 single-channel EEG segments:

- **Set A & B**: Healthy volunteers with eyes open and eyes closed, respectively
- **Set C & D**: Epileptic patients during seizure-free intervals (interictal), recorded from hippocampal formation and epileptogenic zone
- **Set E**: Epileptic patients during seizure activity (ictal)

**Signal Characteristics:**
- Sampling rate: 173.61 Hz
- Segment duration: 23.6 seconds
- Samples per segment: 4097
- Format: Single-channel EEG recordings stored as text files

**Classification Task:**
Binary classification mapping the 5-class problem to seizure detection:
- **Non-Seizure (Class 0)**: Sets A, B, C, D (healthy and interictal)
- **Seizure (Class 1)**: Set E (ictal/seizure activity)

### Data Availability

The dataset should be placed in `data/bonn/` with subfolders named A, B, C, D, E (or Z, O, N, F, S). If the dataset is not available, the code can generate synthetic EEG-like signals for demonstration purposes using the `--use-synthetic` flag.

## Methodology

### Preprocessing Pipeline

1. **Bandpass Filtering**: Butterworth bandpass filter (0.5-60 Hz)
   - Removes DC drift and low-frequency artifacts (< 0.5 Hz)
   - Eliminates high-frequency noise and power line interference (60 Hz)
   - Uses forward-backward filtering (filtfilt) for zero-phase distortion

2. **Normalization**: Z-score normalization per segment
   - Formula: `x_norm = (x - μ) / σ`
   - Ensures consistent input scale for deep learning models
   - Applied only to 1D CNN inputs (not for feature extraction or spectrograms)

### Feature Representations

The project uses three different feature representations optimized for each model type:

#### 1. Handcrafted Features (Classical ML)
Statistical and frequency-domain features extracted from filtered signals:
- **Time-domain**: Mean, Standard deviation, Skewness, Kurtosis
- **Frequency-domain**: Power spectral density (PSD) band powers using Welch's method
  - Delta (0.5-4 Hz): Deep sleep, pathological in awake adults
  - Theta (4-8 Hz): Drowsiness, memory processing
  - Alpha (8-13 Hz): Relaxed wakefulness
  - Beta (13-30 Hz): Active thinking, concentration
  - Gamma (30-60 Hz): Cognitive processing, often elevated during seizures

**Total features**: 9 (4 time-domain + 5 frequency-domain)

#### 2. Raw Time-Series (1D CNN)
Preprocessed signals (filtered and normalized) used directly as input:
- Shape: `(batch_size, channels=1, length=4097)`
- Enables the model to learn optimal temporal filters automatically

#### 3. Spectrograms (2D CNN)
Time-frequency representations generated using Short-Time Fourier Transform (STFT):
- STFT parameters: 64-sample segments with 32-sample overlap
- Log-transform applied to compress dynamic range
- Resized to 64×64 pixels for consistent CNN input
- Shape: `(batch_size, channels=1, height=64, width=64)`

### Model Architectures

#### Classical ML: Random Forest
- **Algorithm**: Random Forest with 100 decision trees
- **Input**: 9-dimensional handcrafted feature vectors
- **Advantages**: Fast training, interpretable, robust to overfitting
- **Purpose**: Baseline comparison against deep learning methods

#### 1D CNN Architecture
```
Input: (Batch, 1, 4097)
├── Conv1d(1→16, kernel=10) + BatchNorm + ReLU + MaxPool(4)
├── Conv1d(16→32, kernel=10) + BatchNorm + ReLU + MaxPool(4)
├── Conv1d(32→64, kernel=10) + BatchNorm + ReLU + MaxPool(4)
├── Flatten → Linear(64×61 → 128) + ReLU + Dropout(0.5)
└── Linear(128 → 2) → Logits
```

**Key Design Choices:**
- Three convolutional blocks progressively extract hierarchical temporal features
- Batch normalization stabilizes training and improves generalization
- Max pooling reduces dimensionality and provides translation invariance
- Dropout prevents overfitting

#### 2D CNN Architecture
```
Input: (Batch, 1, 64, 64)
├── Conv2d(1→16, kernel=3, padding=1) + BatchNorm + ReLU + MaxPool2d(2)
├── Conv2d(16→32, kernel=3, padding=1) + BatchNorm + ReLU + MaxPool2d(2)
├── Conv2d(32→64, kernel=3, padding=1) + BatchNorm + ReLU + MaxPool2d(2)
├── Flatten → Linear(64×8×8 → 128) + ReLU + Dropout(0.5)
└── Linear(128 → 2) → Logits
```

**Key Design Choices:**
- 2D convolutions capture spatiotemporal patterns in spectrograms
- Each pooling layer reduces spatial dimensions by factor of 2 (64→32→16→8)
- Similar architecture to 1D CNN but adapted for 2D image-like inputs

### Training Configuration

- **Data Split**: 60% training, 20% validation, 20% test (stratified)
- **Optimizer**: Adam with learning rate 0.001
- **Loss Function**: Cross-entropy
- **Batch Size**: 32
- **Epochs**: 20 (with early stopping, patience=5)
- **Regularization**: Dropout (0.5), early stopping based on validation accuracy
- **Reproducibility**: Fixed random seed (42) for all random operations

### Evaluation Metrics

- **Accuracy**: Overall classification correctness
- **Precision**: Proportion of predicted seizures that are actual seizures
- **Recall (Sensitivity)**: Proportion of actual seizures correctly identified
- **Specificity**: Proportion of non-seizures correctly identified
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the receiver operating characteristic curve

## Project Structure

```
eeg_seizure_detection/
├── data/
│   └── bonn/              # Dataset files (A, B, C, D, E subfolders)
├── src/
│   ├── __init__.py
│   ├── config.py          # Configuration and hyperparameters
│   ├── data_loader.py     # Data loading and synthetic generation
│   ├── preprocessing.py   # Signal filtering and normalization
│   ├── features.py        # Feature extraction (handcrafted, spectrograms)
│   ├── models.py          # Model definitions (1D CNN, 2D CNN, Random Forest)
│   ├── train.py           # Training and evaluation functions
│   └── utils.py           # Utilities (plotting, metrics, reproducibility)
├── artifacts/             # Saved models and visualization plots
│   ├── best_model_1d.pth
│   ├── best_model_2d.pth
│   ├── cm_*.png           # Confusion matrices
│   ├── roc_*.png          # ROC curves
│   ├── history_*.png      # Training history plots
│   └── raw_signals.png    # Sample raw EEG signals
├── main.py                # Main execution script
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Dependencies

Install required packages:

```bash
pip install -r requirements.txt
```

**Required packages:**
- `numpy`: Numerical computations
- `pandas`: Data manipulation (if needed)
- `matplotlib`: Plotting and visualization
- `seaborn`: Statistical visualization
- `scipy`: Signal processing and scientific computing
- `scikit-learn`: Classical machine learning
- `torch`: PyTorch deep learning framework

### Dataset Setup

1. Download the Bonn EEG dataset from the official source
2. Extract and organize files into `data/bonn/` with subfolders:
   - `A/` (or `Z/`): Healthy, eyes open
   - `B/` (or `O/`): Healthy, eyes closed
   - `C/` (or `N/`): Epileptic, interictal (hippocampal)
   - `D/` (or `F/`): Epileptic, interictal (epileptogenic zone)
   - `E/` (or `S/`): Epileptic, ictal (seizure)

**Note**: If the dataset is not available, the code can generate synthetic data for demonstration using the `--use-synthetic` flag.

## Usage

### Basic Execution

Run the complete pipeline (data loading, preprocessing, training, evaluation):

```bash
python eeg_seizure_detection/main.py
```

### Using Synthetic Data

If the real dataset is not available:

```bash
python eeg_seizure_detection/main.py --use-synthetic
```

### What the Script Does

1. **Data Loading**: Loads Bonn dataset or generates synthetic data
2. **Preprocessing**: Applies filtering and normalization
3. **Feature Extraction**: Extracts handcrafted features, prepares 1D signals, and computes spectrograms
4. **Data Splitting**: Splits data into train/validation/test sets (stratified)
5. **Data Leakage Check**: Verifies no overlap between splits
6. **Model Training**: Trains all three models sequentially
7. **Evaluation**: Computes comprehensive metrics and generates visualizations
8. **Results**: Displays comparison table and saves all outputs to `artifacts/`

### Output Files

After execution, the `artifacts/` directory contains:

- **Models**: `best_model_1d.pth`, `best_model_2d.pth` (saved PyTorch model weights)
- **Confusion Matrices**: `cm_ml.png`, `cm_1d.png`, `cm_2d.png`
- **ROC Curves**: `roc_ml.png`, `roc_1d.png`, `roc_2d.png`
- **Training History**: `history_1d.png`, `history_2d.png` (loss and accuracy over epochs)
- **Raw Signals**: `raw_signals.png` (sample EEG signals visualization)

## Results

### Expected Performance

On the Bonn dataset, the models typically achieve:

| Model | Accuracy | F1-Score | AUC-ROC | Notes |
|-------|----------|----------|---------|-------|
| **Random Forest** | ~95-98% | ~95-98% | ~0.98-0.99 | Fast, interpretable baseline |
| **1D CNN** | ~97-99% | ~97-99% | ~0.99 | Learns optimal temporal filters |
| **2D CNN** | ~97-99% | ~97-99% | ~0.99 | Captures time-frequency patterns |

**Note**: Actual results depend on the specific data split and hyperparameters. The Bonn dataset is relatively small (500 samples total), so results may vary slightly between runs.

### Key Findings

1. **Deep Learning Advantage**: Both CNN models generally outperform or match the classical ML baseline, demonstrating the ability to learn complex feature hierarchies automatically.

2. **1D vs 2D CNN**: Performance is typically similar, but:
   - **1D CNN**: More computationally efficient, directly processes time-series
   - **2D CNN**: Leverages visual patterns in spectrograms, may capture frequency relationships better

3. **Feature Engineering**: Handcrafted features (Random Forest) provide strong baseline performance, showing that domain knowledge (EEG frequency bands) remains valuable.

4. **Generalization**: All models achieve high performance, indicating that seizure patterns are distinguishable in the Bonn dataset's single-channel recordings.

### Limitations

- **Small Dataset**: 500 samples total limits generalization assessment
- **Single Channel**: Real-world applications often use multi-channel EEG
- **Binary Classification**: Does not distinguish between different seizure types
- **Short Segments**: 23.6-second segments may not capture full seizure evolution

## Technical Details

### Why These Approaches?

1. **Classical ML (Random Forest)**: Provides interpretable baseline and demonstrates that handcrafted features can achieve high performance. Useful for understanding which signal characteristics are most discriminative.

2. **1D CNN**: Natural choice for time-series data. Learns hierarchical temporal patterns without manual feature engineering. Efficient and directly processes raw signals.

3. **2D CNN**: Exploits the time-frequency representation (spectrogram) as a 2D image. Can capture relationships between frequency bands and temporal evolution simultaneously.

### Design Rationale

- **Bandpass Filtering (0.5-60 Hz)**: Removes artifacts while preserving clinically relevant EEG frequencies. 60 Hz cutoff eliminates power line interference common in EEG recordings.

- **Z-score Normalization**: Essential for deep learning to ensure stable gradient flow. Applied per-segment to handle amplitude variations between recordings.

- **Stratified Splitting**: Maintains class distribution across splits, crucial for imbalanced datasets (though Bonn dataset is balanced).

- **Early Stopping**: Prevents overfitting on small dataset by monitoring validation performance.

- **Data Leakage Prevention**: Explicit checks ensure no signal appears in multiple splits, maintaining evaluation integrity.

### Computational Requirements

- **Training Time**: ~5-15 minutes on CPU, ~1-3 minutes on GPU (depending on hardware)
- **Memory**: ~2-4 GB RAM
- **Storage**: ~100 MB for models and artifacts

## References

1. **Bonn EEG Dataset**: 
   - Andrzejak, R. G., et al. (2001). "Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state." Physical Review E, 64(6), 061907.

2. **EEG Signal Processing**:
   - Sanei, S., & Chambers, J. A. (2013). "EEG Signal Processing." John Wiley & Sons.

3. **Deep Learning for EEG**:
   - Roy, Y., et al. (2019). "Deep learning-based electroencephalography analysis: a systematic review." Journal of Neural Engineering, 16(5), 051001.

4. **Seizure Detection**:
   - Acharya, U. R., et al. (2013). "Automated EEG analysis of epilepsy: A review." Knowledge-Based Systems, 45, 147-165.

## License

This project is intended for educational and research purposes. Please ensure compliance with dataset usage terms when using the Bonn EEG dataset.

## Acknowledgments

- University of Bonn for providing the publicly available EEG dataset
- PyTorch and scikit-learn communities for excellent open-source tools

---

**Note**: This project is designed for academic and educational purposes. For clinical applications, additional validation, regulatory approval, and medical expertise are required.
