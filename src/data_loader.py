"""
Data loading module for the Bonn EEG dataset.
Handles loading from text files and synthetic data generation for testing.
"""

import os
import glob
import numpy as np
from torch.utils.data import Dataset
from .config import DATA_DIR, N_SAMPLES, CLASS_MAPPING_5, SAMPLING_RATE

def load_bonn_data(data_dir=DATA_DIR, allow_synthetic=False):
    """
    Loads the Bonn EEG dataset from text files.
    Expected structure: data_dir/{A,B,C,D,E}/*.txt or data_dir/{Z,O,N,F,S}/*.txt
    
    Args:
        data_dir: Path to the Bonn dataset directory
        allow_synthetic: If True, generates synthetic data when real data is missing
    
    Returns:
        X (np.array): Signals (n_samples, 4097)
        y (np.array): Labels (n_samples,) - 5-class labels (0-4)
    """
    X = []
    y = []
    
    # Check if directory exists
    if not os.path.exists(data_dir):
        if allow_synthetic:
            print(f"Data directory {data_dir} not found. Using synthetic data.")
            return generate_synthetic_data()
        else:
            raise FileNotFoundError(f"Data directory {data_dir} not found. Please download the Bonn dataset or use --use-synthetic.")

    # Map folder names to classes
    # We look for folders starting with the key letters
    found_data = False
    
    # Standard folder names in Bonn dataset are often just the letters or 'Set A', etc.
    # We will search for subdirectories
    subdirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    
    if not subdirs:
         if allow_synthetic:
             print(f"No subdirectories found in {data_dir}. Using synthetic data.")
             return generate_synthetic_data()
         else:
             raise FileNotFoundError(f"No subdirectories found in {data_dir}. Please check your data structure.")

    print(f"Found subdirectories: {subdirs}")
    
    for subdir in subdirs:
        # Map folder name to class label using first letter matching
        # Handles both 'A' and 'Set A' style folder names
        label = None
        for key, val in CLASS_MAPPING_5.items():
            if subdir.upper().startswith(key) or subdir.upper() == key:
                label = val
                break
        
        if label is None:
            continue
            
        folder_path = os.path.join(data_dir, subdir)
        files = glob.glob(os.path.join(folder_path, '*.txt'))
        
        for fpath in files:
            try:
                # Read text file (single column of numbers)
                signal = np.loadtxt(fpath)
                # Only include signals with exact expected length
                if len(signal) == N_SAMPLES:
                    X.append(signal)
                    y.append(label)
            except Exception as e:
                print(f"Error reading {fpath}: {e}")
                
    if len(X) == 0:
        print("No valid data found. Using synthetic data.")
        return generate_synthetic_data()
        
    X = np.array(X)
    y = np.array(y)
    print(f"Loaded {len(X)} segments from {data_dir}")
    return X, y

def generate_synthetic_data(n_samples_per_class=100):
    """
    Generates synthetic EEG-like signals for testing when real data is unavailable.
    
    Note: Synthetic signals approximate real EEG characteristics:
    - Classes 0-1: Healthy (alpha/beta waves, low amplitude)
    - Classes 2-3: Interictal (theta waves with spikes)
    - Class 4: Ictal (high-frequency, high-amplitude, frequency-modulated)
    
    Args:
        n_samples_per_class: Number of synthetic samples per class
    
    Returns:
        X (np.array): Synthetic signals (n_samples, 4097)
        y (np.array): Labels (n_samples,)
    """
    print("Generating synthetic data...")
    X = []
    y = []
    
    t = np.linspace(0, N_SAMPLES/SAMPLING_RATE, N_SAMPLES)
    
    for label in range(5):
        for _ in range(n_samples_per_class):
            noise = np.random.normal(0, 0.5, N_SAMPLES)
            
            if label in [0, 1]: # Healthy
                # Alpha/Beta waves (8-30Hz)
                freq = np.random.uniform(8, 15)
                amp = np.random.uniform(10, 30)
                signal = amp * np.sin(2 * np.pi * freq * t) + noise
                
            elif label in [2, 3]: # Interictal
                # Slower waves + occasional spikes
                freq = np.random.uniform(4, 8) # Theta
                amp = np.random.uniform(30, 80)
                signal = amp * np.sin(2 * np.pi * freq * t)
                # Add spikes
                n_spikes = np.random.randint(1, 5)
                for _ in range(n_spikes):
                    spike_idx = np.random.randint(0, N_SAMPLES)
                    signal[spike_idx:min(spike_idx+10, N_SAMPLES)] += 200
                signal += noise
                
            elif label == 4: # Ictal (Seizure)
                # High frequency, high amplitude
                freq = np.random.uniform(15, 30) # Beta/Gamma
                amp = np.random.uniform(100, 300)
                # Frequency modulation to simulate seizure evolution
                signal = amp * np.sin(2 * np.pi * freq * t + np.sin(2*np.pi*0.5*t)) + noise * 5
                
            X.append(signal)
            y.append(label)
            
    return np.array(X), np.array(y)

class BonnDataset(Dataset):
    """
    PyTorch Dataset wrapper for Bonn EEG signals.
    Supports optional transforms for data augmentation or feature extraction.
    """
    def __init__(self, X, y, transform=None, target_transform=None):
        """
        Args:
            X (np.array): Signal array (n_samples, signal_length)
            y (np.array): Label array (n_samples,)
            transform: Optional transform to apply to signals
            target_transform: Optional transform to apply to labels
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.transform = transform
        self.target_transform = target_transform
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        
        if self.transform:
            x = self.transform(x)
            
        if self.target_transform:
            y = self.target_transform(y)
            
        return x, y
