"""
Feature extraction module for EEG signals.
Includes handcrafted statistical features and spectrogram computation.
"""

import numpy as np
from scipy.stats import skew, kurtosis
from scipy.signal import welch, spectrogram
from scipy.ndimage import zoom
from .config import SAMPLING_RATE

def extract_handcrafted_features(signal, fs=SAMPLING_RATE):
    """
    Extracts handcrafted features from EEG signals for classical ML models.
    
    Features extracted:
    - Time domain: Mean, Standard deviation, Skewness, Kurtosis
    - Frequency domain: Band power for Delta, Theta, Alpha, Beta, Gamma bands
    
    Note: These features capture signal characteristics that distinguish
    seizure from non-seizure activity (e.g., increased high-frequency power during seizures).
    
    Args:
        signal: 1D EEG signal array
        fs: Sampling frequency (Hz)
    
    Returns:
        Feature vector (9 features: 4 time-domain + 5 frequency-domain)
    """
    # Time-domain statistical features
    f_mean = np.mean(signal)
    f_std = np.std(signal)
    f_skew = skew(signal)  # Measures asymmetry of distribution
    f_kurt = kurtosis(signal)  # Measures tail heaviness (peakedness)
    
    # Frequency-domain: Power Spectral Density (PSD) using Welch's method
    # Welch's method reduces variance by averaging periodograms of overlapping segments
    freqs, psd = welch(signal, fs, nperseg=int(fs * 2))  # 2-second windows
    
    # EEG frequency bands and their clinical significance:
    # Delta (0.5-4 Hz): Deep sleep, pathological in awake adults
    # Theta (4-8 Hz): Drowsiness, memory processing
    # Alpha (8-13 Hz): Relaxed wakefulness, eyes closed
    # Beta (13-30 Hz): Active thinking, concentration
    # Gamma (30-60 Hz): Cognitive processing, seizures often show increased gamma
    bands = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 60)
    }
    
    # Compute band power by integrating PSD over each frequency band
    band_powers = []
    for band, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        power = np.sum(psd[idx])  # Integration via summation
        band_powers.append(power)
    
    features = np.array([f_mean, f_std, f_skew, f_kurt] + band_powers)
    return features

def compute_spectrogram(signal, fs=SAMPLING_RATE, nperseg=64, noverlap=32, target_shape=(64, 64)):
    """
    Computes spectrogram (time-frequency representation) for 2D CNN input.
    
    Note: Spectrograms convert 1D time-series into 2D images showing frequency
    content over time. This enables 2D convolutions to learn spatiotemporal patterns.
    
    Args:
        signal: 1D EEG signal array
        fs: Sampling frequency (Hz)
        nperseg: Length of each segment for Short-Time Fourier Transform (STFT)
        noverlap: Number of overlapping samples between segments
        target_shape: Desired output dimensions (height, width) for CNN input
    
    Returns:
        2D spectrogram array with shape target_shape, normalized to [0, 1]
    """
    # Compute spectrogram using STFT
    f, t, Sxx = spectrogram(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)
    
    # Log-transform to compress dynamic range (power values span orders of magnitude)
    # Small epsilon prevents log(0) which would occur for zero-power frequencies
    Sxx_log = np.log(Sxx + 1e-10)
    
    # Min-max normalization to [0, 1] for image-like representation
    S_min = Sxx_log.min()
    S_max = Sxx_log.max()
    if S_max - S_min > 0:
        Sxx_norm = (Sxx_log - S_min) / (S_max - S_min)
    else:
        Sxx_norm = Sxx_log
    
    # Resize to target shape using bilinear interpolation
    # This ensures consistent input dimensions for the 2D CNN
    zoom_factors = (target_shape[0] / Sxx_norm.shape[0], target_shape[1] / Sxx_norm.shape[1])
    Sxx_resized = zoom(Sxx_norm, zoom_factors, order=1)
    
    return Sxx_resized
