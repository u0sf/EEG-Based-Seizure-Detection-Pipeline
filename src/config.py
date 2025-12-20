"""
Configuration file containing all hyperparameters and dataset settings.
"""

import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Parent of src directory
DATA_DIR = os.path.join(BASE_DIR, 'data', 'bonn')
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')

os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# EEG Signal Parameters (Bonn Dataset specifications)
SAMPLING_RATE = 173.61  # Hz - Bonn dataset sampling frequency
SEGMENT_DURATION = 23.6  # seconds per segment
N_SAMPLES = 4097  # samples per segment (sampling_rate * duration ≈ 4097)

# Dataset Class Mappings
# Bonn dataset contains 5 classes: A/Z, B/O, C/N, D/F, E/S
# A/Z: Healthy subjects, eyes open
# B/O: Healthy subjects, eyes closed
# C/N: Epileptic patients, interictal (hippocampal formation)
# D/F: Epileptic patients, interictal (epileptogenic zone)
# E/S: Epileptic patients, ictal (seizure activity)
CLASS_MAPPING_5 = {
    'A': 0, 'Z': 0,
    'B': 1, 'O': 1,
    'C': 2, 'N': 2,
    'D': 3, 'F': 3,
    'E': 4, 'S': 4
}

BINARY_CLASS_NAMES = ['Non-Seizure', 'Seizure']

# Preprocessing Parameters
# Bandpass filter: 0.5-60 Hz removes DC drift and high-frequency noise
# 60 Hz is below Nyquist frequency (~86 Hz) and eliminates power line interference
FILTER_LOW_CUT = 0.5  # Hz
FILTER_HIGH_CUT = 60.0  # Hz

# Training Hyperparameters
SEED = 42  # Random seed for reproducibility
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
TEST_SIZE = 0.2  # 20% of data for testing
VAL_SIZE = 0.2  # 20% of remaining data for validation (16% of total)
