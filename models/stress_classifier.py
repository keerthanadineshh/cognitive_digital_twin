import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
import os
import threading


# ═══════════════════════════════════════════════════════════
#  1D-CNN Model for Stress Classification
# ═══════════════════════════════════════════════════════════
class StressCNN(nn.Module):
    """
    1D Convolutional Neural Network for classifying stress intensity
    from physiological time-series signals (HR, EDA, TEMP, RESP).
    Architecture: Conv1D → BatchNorm → ReLU → Pool → Conv1D → Pool → FC → Softmax
    """
    def __init__(self, n_channels=4, seq_length=64, n_classes=4):
        super(StressCNN, self).__init__()
        self.conv_block = nn.Sequential(
            # Block 1
            nn.Conv1d(n_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            # Block 2
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            # Block 3
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        # x shape: (batch, channels, seq_length)
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def predict_proba(self, x):
        """Get class probabilities"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)


# ═══════════════════════════════════════════════════════════
#  WESAD-Style Synthetic Data Generator
# ═══════════════════════════════════════════════════════════
class WESADDataGenerator:
    """
    Generates synthetic physiological time-series data mimicking WESAD dataset
    patterns. WESAD records HR, EDA, Temperature, and Respiration across
    conditions: Baseline (no stress), Amusement (low), Stress (medium/high).

    Each sample = 4 channels × 64 time steps (simulating a short window).
    """
    STRESS_PROFILES = {
        0: {  # No stress (baseline)
            'hr': (68, 4), 'eda': (0.25, 0.04),
            'temp': (36.4, 0.15), 'resp': (14, 1.5),
        },
        1: {  # Low stress (mild arousal / amusement)
            'hr': (78, 5), 'eda': (0.45, 0.07),
            'temp': (36.6, 0.15), 'resp': (16, 1.8),
        },
        2: {  # Medium stress (moderate stress)
            'hr': (90, 7), 'eda': (0.70, 0.10),
            'temp': (36.85, 0.20), 'resp': (20, 2.5),
        },
        3: {  # High stress (acute stress)
            'hr': (105, 9), 'eda': (0.95, 0.14),
            'temp': (37.1, 0.25), 'resp': (25, 3.0),
        },
    }

    @classmethod
    def generate(cls, n_samples=2000, seq_length=64):
        """
        Generate WESAD-structured physiological windows.
        Returns: X (n_samples, 4, seq_length), y (n_samples,)
        """
        X = np.zeros((n_samples, 4, seq_length), dtype=np.float32)
        y = np.zeros(n_samples, dtype=np.int64)

        for i in range(n_samples):
            level = np.random.randint(0, 4)
            y[i] = level
            profile = cls.STRESS_PROFILES[level]

            # Generate realistic time-series with trend + noise
            for ch_idx, key in enumerate(['hr', 'eda', 'temp', 'resp']):
                mean, std = profile[key]
                # Base signal with smooth variation
                t = np.linspace(0, 2 * np.pi, seq_length)
                base = mean + std * 0.4 * np.sin(t + np.random.uniform(0, 2 * np.pi))
                # Add physiological noise
                noise = np.random.normal(0, std * 0.6, seq_length)
                # Add occasional spikes for realism
                if np.random.random() > 0.7:
                    spike_pos = np.random.randint(10, seq_length - 10)
                    noise[spike_pos:spike_pos + 3] += std * np.random.choice([-1, 1])
                X[i, ch_idx, :] = base + noise

        return X, y

    @classmethod
    def vitals_to_window(cls, user_inputs, seq_length=64):
        """
        Convert single-point user vitals to a time-series window for model input.
        Simulates a short recording window around the given values.
        """
        hr = user_inputs.get('heart_rate', 75)
        sleep = user_inputs.get('sleep_hours', 7)
        bp_sys = user_inputs.get('bp_systolic', 120)
        step_count = user_inputs.get('step_count', 5000)

        # Estimate physiological values from user inputs
        eda_est = 0.2 + (hr - 60) * 0.012 + max(0, 7 - sleep) * 0.08
        temp_est = 36.3 + (hr - 60) * 0.01 + max(0, 7 - sleep) * 0.05
        resp_est = 12 + (hr - 60) * 0.15 + max(0, 7 - sleep) * 0.5

        window = np.zeros((1, 4, seq_length), dtype=np.float32)
        t = np.linspace(0, 2 * np.pi, seq_length)

        channels = [
            (hr, max(3, hr * 0.04)),
            (eda_est, max(0.02, eda_est * 0.1)),
            (temp_est, 0.15),
            (resp_est, max(1, resp_est * 0.08)),
        ]
        for ch_idx, (mean, std) in enumerate(channels):
            base = mean + std * 0.3 * np.sin(t + np.random.uniform(0, 2 * np.pi))
            noise = np.random.normal(0, std * 0.5, seq_length)
            window[0, ch_idx, :] = base + noise

        return window


# ═══════════════════════════════════════════════════════════
#  Stress Classifier (Main Interface)
# ═══════════════════════════════════════════════════════════
class StressClassifier:
    """
    Deep learning stress classifier using 1D-CNN on WESAD-style data.
    Learns stress patterns from physiological signals and categorises
    stress intensity into 4 levels: No Stress, Low, Medium, High.
    Outputs are converted to signals for the Digital Twin Encoder.
    """
    def __init__(self, seq_length=64, device=None):
        self.seq_length = seq_length
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = StressCNN(n_channels=4, seq_length=seq_length, n_classes=4).to(self.device)
        self.is_trained = False
        self.is_training = False
        self._lock = threading.Lock()

    def train(self, X_train=None, y_train=None, epochs=30, batch_size=64, lr=0.001):
        """
        Train the 1D-CNN stress classifier.
        If no data provided, generates WESAD-structured synthetic data.
        """
        with self._lock:
            if self.is_trained:
                return

            self.is_training = True
            if X_train is None or y_train is None:
                X_train, y_train = WESADDataGenerator.generate(
                    n_samples=2000, seq_length=self.seq_length
                )

            # Convert to tensors
            X_tensor = torch.FloatTensor(X_train).to(self.device)
            y_tensor = torch.LongTensor(y_train).to(self.device)

            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(self.model.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

            self.model.train()
            for epoch in range(epochs):
                total_loss = 0
                for X_batch, y_batch in dataloader:
                    optimizer.zero_grad()
                    outputs = self.model(X_batch)
                    loss = criterion(outputs, y_batch)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                scheduler.step()

            self.is_trained = True
            self.is_training = False

    def predict_stress_intensity(self, features=None, user_inputs=None):
        """
        Predict stress level: 0 (no stress), 1 (low), 2 (medium), 3 (high)
        Returns: dict with stress_intensity, confidence, and signal vector.
        """
        if not self.is_trained and not self.is_training:
            self.train()

        # Wait if currently training
        if self.is_training:
            with self._lock:
                pass

        if user_inputs is not None:
            # Convert user vitals to a physiological window
            window = WESADDataGenerator.vitals_to_window(user_inputs, self.seq_length)
        elif features is not None:
            window = features if len(features.shape) == 3 else features.reshape(1, 4, self.seq_length)
        else:
            window = np.random.randn(1, 4, self.seq_length).astype(np.float32)

        # Run through 1D-CNN
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(window).to(self.device)
            probs = self.model.predict_proba(x)[0].cpu().numpy()

        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])

        return {
            'stress_intensity': prediction,
            'confidence': confidence,
            'signal': self._convert_to_signal(prediction),
        }

    def _convert_to_signal(self, stress_level):
        """Convert stress intensity to one-hot signal for digital twin"""
        signal_map = {
            0: [1, 0, 0, 0],
            1: [0, 1, 0, 0],
            2: [0, 0, 1, 0],
            3: [0, 0, 0, 1],
        }
        return signal_map.get(stress_level, [0, 0, 0, 0])

    # ── Static helpers (preserved API for app.py) ──────────
    @staticmethod
    def get_intensity_label(level):
        return {0: "No Stress", 1: "Low Stress", 2: "Medium Stress", 3: "High Stress"}.get(level, "Unknown")

    @staticmethod
    def get_intensity_color(level):
        return {0: "#48bb78", 1: "#4299e1", 2: "#ed8936", 3: "#f56565"}.get(level, "#a0aec0")

    @staticmethod
    def get_intensity_icon(level):
        return {0: "😌", 1: "😐", 2: "😟", 3: "😰"}.get(level, "❓")

    # ── Save / Load ────────────────────────────────────────
    def save_model(self, path='models/saved/stress_classifier.pth'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'is_trained': self.is_trained,
        }, path)

    def load_model(self, path='models/saved/stress_classifier.pth'):
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.is_trained = checkpoint.get('is_trained', True)