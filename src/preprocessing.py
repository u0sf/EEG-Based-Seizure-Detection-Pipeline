"""
Preprocessing module for EEG signal filtering and normalization.
"""

import numpy as np
from scipy.signal import butter, filtfilt
from .config import SAMPLING_RATE, FILTER_LOW_CUT, FILTER_HIGH_CUT

def butter_bandpass(lowcut, highcut, fs, order=5):
    """
    Creates Butterworth bandpass filter coefficients.
    
    Note: Butterworth filter provides flat frequency response in passband
    with gradual roll-off, suitable for EEG signal processing.
    
    Args:
        lowcut: Lower cutoff frequency (Hz)
        highcut: Upper cutoff frequency (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order (higher = sharper cutoff, but more phase distortion)
    
    Returns:
        b, a: Filter coefficients (numerator, denominator)
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass_filter(data, lowcut=FILTER_LOW_CUT, highcut=FILTER_HIGH_CUT, fs=SAMPLING_RATE, order=5):
    """
    Applies a Butterworth bandpass filter using forward-backward filtering (filtfilt).
    
    Note: filtfilt provides zero-phase distortion by filtering twice (forward and backward),
    which is important for preserving signal morphology in EEG analysis.
    
    Args:
        data: 1D EEG signal array
        lowcut: Lower frequency cutoff (Hz)
        highcut: Upper frequency cutoff (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
    
    Returns:
        Filtered signal with same length as input
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def normalize_signal(data):
    """
    Applies Z-score normalization (standardization) to the signal.
    Formula: x_norm = (x - μ) / σ
    
    Note: Normalization is crucial for deep learning models to ensure
    consistent input scale and stable gradient flow during training.
    
    Args:
        data: 1D EEG signal array
    
    Returns:
        Normalized signal with zero mean and unit variance
    """
    mean = np.mean(data)
    std = np.std(data)
    if std == 0:
        return data - mean
    return (data - mean) / std

def preprocess_pipeline(signal, apply_filter=True, apply_norm=True):
    """
    Complete preprocessing pipeline for EEG signals.
    
    Args:
        signal: Raw EEG signal array
        apply_filter: Whether to apply bandpass filtering
        apply_norm: Whether to apply Z-score normalization
    
    Returns:
        Preprocessed signal ready for feature extraction or model input
    """
    processed = signal
    if apply_filter:
        processed = apply_bandpass_filter(processed)
    if apply_norm:
        processed = normalize_signal(processed)
    return processed
