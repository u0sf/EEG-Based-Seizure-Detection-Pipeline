"""
Neural network models and classical ML classifiers for EEG seizure detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

class Simple1DCNN(nn.Module):
    """
    1D Convolutional Neural Network for raw time-series EEG signals.
    
    Architecture: Three convolutional blocks with batch normalization and max pooling,
    followed by fully connected layers for binary classification.
    
    Input shape: (Batch, channels=1, length=4097)
    Output: Logits for 2 classes (Non-Seizure, Seizure)
    """
    def __init__(self, num_classes=2):
        super(Simple1DCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=10, stride=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool1 = nn.MaxPool1d(kernel_size=4, stride=4)
        
        # Block 2
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=10, stride=1)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool2 = nn.MaxPool1d(kernel_size=4, stride=4)
        
        # Block 3
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=10, stride=1)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool3 = nn.MaxPool1d(kernel_size=4, stride=4)
        
        # Fully Connected Layers
        # Size calculation after convolutions and pooling:
        # Input: 4097 → After Block 1: (4097-10+1)/4 = 1022 → After Block 2: (1022-10+1)/4 = 253 → After Block 3: (253-10+1)/4 = 61
        self.fc1 = nn.Linear(64 * 61, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # Ensure input has channel dimension: (Batch, 1, Length)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        # Three convolutional blocks: Conv → BatchNorm → ReLU → MaxPool
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  # Dropout for regularization
        x = self.fc2(x)
        return x

class Simple2DCNN(nn.Module):
    """
    2D Convolutional Neural Network for spectrogram images.
    
    Architecture: Three 2D convolutional blocks with batch normalization and max pooling,
    followed by fully connected layers for binary classification.
    
    Input shape: (Batch, channels=1, height=64, width=64)
    Output: Logits for 2 classes (Non-Seizure, Seizure)
    """
    def __init__(self, num_classes=2):
        super(Simple2DCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2, 2) # 64 -> 32
        
        # Block 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2) # 32 -> 16
        
        # Block 3
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2, 2) # 16 -> 8
        
        # FC
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # Ensure input has channel dimension: (Batch, 1, H, W)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Three 2D convolutional blocks: Conv → BatchNorm → ReLU → MaxPool
        # Each pooling reduces spatial dimensions by factor of 2: 64→32→16→8
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class ClassicalClassifier:
    """
    Wrapper for classical machine learning classifiers using handcrafted features.
    Provides baseline performance comparison against deep learning models.
    """
    def __init__(self, model_type='rf'):
        """
        Args:
            model_type: 'rf' for Random Forest (default)
        """
        if model_type == 'rf':
            # Random Forest: ensemble of decision trees, robust to overfitting
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X_train, y_train):
        """Train the classifier on handcrafted features."""
        self.model.fit(X_train, y_train)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the classifier and return predictions and probabilities.
        
        Returns:
            acc: Accuracy score
            f1: F1-score (weighted average)
            y_pred: Predicted class labels
            y_probs: Probability of positive class (seizure)
        """
        y_pred = self.model.predict(X_test)
        y_probs = self.model.predict_proba(X_test)[:, 1]  # Probability of class 1 (Seizure)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        return acc, f1, y_pred, y_probs
