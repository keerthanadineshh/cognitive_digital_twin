import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os


# ═══════════════════════════════════════════════════════════
#  LSTM Model for Temporal Trajectory Prediction
# ═══════════════════════════════════════════════════════════
class TrajectoryLSTM(nn.Module):
    """
    LSTM network that predicts tomorrow's mental health score (0-10)
    from twin memory encoding + current user vitals.

    Input: 25-dim vector (20 twin memory + 5 vitals)
    Architecture: FC expansion → LSTM sequence processing → FC → score
    """
    def __init__(self, input_dim=25, hidden_dim=64, n_layers=2, seq_steps=8):
        super(TrajectoryLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.seq_steps = seq_steps

        # Expand input into a temporal sequence for LSTM processing
        self.input_expansion = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # LSTM for temporal pattern learning
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim, n_layers,
            batch_first=True, dropout=0.1,
        )

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),  # Output 0-1, scaled to 0-10 externally
        )

    def forward(self, x):
        """
        x shape: (batch, input_dim)
        Returns: predicted score (batch, 1) in range [0, 1]
        """
        # Expand to sequence: (batch, seq_steps, hidden_dim)
        h = self.input_expansion(x)
        h = h.unsqueeze(1).repeat(1, self.seq_steps, 1)

        # LSTM processing
        lstm_out, _ = self.lstm(h)
        # Use final hidden state
        final_hidden = lstm_out[:, -1, :]

        # Predict score
        score = self.predictor(final_hidden)
        return score


import threading

# ═══════════════════════════════════════════════════════════
#  Trajectory Predictor (Main Interface)
# ═══════════════════════════════════════════════════════════
class TrajectoryPredictor:
    """
    Deep learning temporal trajectory predictor. Uses twin memory
    encoding (from LSTM Autoencoder) + user vitals to predict
    tomorrow's mental health score using an LSTM network.
    """
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = TrajectoryLSTM(input_dim=25, hidden_dim=64, n_layers=2).to(self.device)
        self.is_trained = False
        self.is_training = False
        self._lock = threading.Lock()

    def prepare_input(self, twin_memory_encoding, user_inputs):
        """
        Combine twin memory encoding (20-dim) with user vitals (5-dim).
        Returns: (1, 25) tensor
        """
        memory_features = twin_memory_encoding
        if len(memory_features) < 20:
            memory_features = np.concatenate([memory_features, np.zeros(20 - len(memory_features))])
        memory_features = memory_features[:20]

        input_features = np.array([
            user_inputs.get('heart_rate', 70) / 120.0,       # Normalize HR
            user_inputs.get('bp_systolic', 120) / 180.0,     # Normalize BP sys
            user_inputs.get('bp_diastolic', 80) / 120.0,     # Normalize BP dia
            user_inputs.get('sleep_hours', 7) / 12.0,        # Normalize sleep
            user_inputs.get('step_count', 5000) / 20000.0,   # Normalize steps
        ], dtype=np.float32)

        combined = np.concatenate([memory_features, input_features]).astype(np.float32)
        return combined.reshape(1, -1)

    def generate_synthetic_training_data(self, n_samples=3000):
        """
        Generate realistic training data for the trajectory model.
        Maps (memory_encoding + vitals) → mental_health_score
        """
        X = []
        y = []

        for _ in range(n_samples):
            # Random twin memory encoding (simulates autoencoder output)
            memory = np.random.randn(20).astype(np.float32) * 0.5

            # Random normalized vitals
            hr = np.random.uniform(0.3, 1.0)         # 36-120 bpm normalized
            bp_sys = np.random.uniform(0.5, 1.0)     # 90-180 normalized
            bp_dia = np.random.uniform(0.5, 1.0)     # 60-120 normalized
            sleep = np.random.uniform(0.1, 1.0)      # 1.2-12 hrs normalized
            steps = np.random.uniform(0.0, 1.0)      # 0-20K normalized

            # Mental health score formula (complex, non-linear)
            score = 0.5  # baseline (maps to 5.0 on 0-10 scale)

            # Sleep is the strongest positive factor
            score += (sleep - 0.5) * 0.35

            # High heart rate is negative
            score -= (hr - 0.5) * 0.2

            # Exercise (steps) is positive
            score += (steps - 0.25) * 0.15

            # BP deviation from normal is negative
            bp_deviation = abs(bp_sys - 0.67) + abs(bp_dia - 0.67)
            score -= bp_deviation * 0.1

            # Memory encoding influence (average of first few dims)
            memory_stress = np.mean(memory[:4])
            score -= memory_stress * 0.1

            # Add noise
            score += np.random.normal(0, 0.05)
            score = np.clip(score, 0.0, 1.0)

            features = np.concatenate([memory, [hr, bp_sys, bp_dia, sleep, steps]])
            X.append(features)
            y.append(score)

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def train(self, X_train=None, y_train=None, epochs=40, batch_size=64, lr=0.001):
        """Train the LSTM trajectory predictor."""
        with self._lock:
            if self.is_trained:
                return

            self.is_training = True
            if X_train is None or y_train is None:
                X_train, y_train = self.generate_synthetic_training_data()

            X_tensor = torch.FloatTensor(X_train).to(self.device)
            y_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)

            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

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

    def predict_tomorrow(self, twin_memory_encoding, user_inputs):
        """
        Predict tomorrow's mental health state using the LSTM model.
        Returns: dict with mental_health_score (0-10), risk_level, stress_probability
        """
        if not self.is_trained and not self.is_training:
            self.train()

        # Wait if currently training in another thread
        if self.is_training:
            with self._lock:
                pass

        features = self.prepare_input(twin_memory_encoding, user_inputs)

        # Run through LSTM model
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(features).to(self.device)
            raw_score = self.model(x).cpu().item()  # 0-1 range

        # Scale to 0-10
        prediction = round(raw_score * 10, 2)
        prediction = np.clip(prediction, 0, 10)

        # Categorize risk
        if prediction >= 7:
            risk_level = "Low Risk - Good mental health expected"
        elif prediction >= 4:
            risk_level = "Moderate Risk - Some stress expected"
        else:
            risk_level = "High Risk - Elevated stress/anxiety expected"

        return {
            'mental_health_score': float(prediction),
            'risk_level': risk_level,
            'stress_probability': self._estimate_stress_probability(prediction),
        }

    def _estimate_stress_probability(self, score):
        """Convert mental health score to stress probability"""
        return round((10 - score) / 10, 2)

    # ── Save / Load ────────────────────────────────────────
    def save_model(self, path='models/saved/trajectory_predictor.pth'):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'is_trained': self.is_trained,
        }, path)

    def load_model(self, path='models/saved/trajectory_predictor.pth'):
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.is_trained = checkpoint.get('is_trained', True)