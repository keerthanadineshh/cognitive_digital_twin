import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import torch.optim as optim
from collections import deque
import pandas as pd
import threading


# ═══════════════════════════════════════════════════════════
#  LSTM Autoencoder for Twin Memory Encoding
# ═══════════════════════════════════════════════════════════
class TwinAutoencoder(nn.Module):
    """
    LSTM Autoencoder that learns compressed representations of
    stress signal sequences. The encoder LSTM maps variable-length
    signal history into a fixed-size latent vector (twin memory).
    The decoder reconstructs the original sequence for training.
    """
    def __init__(self, input_dim=5, hidden_dim=32, latent_dim=20, n_layers=2):
        super(TwinAutoencoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_layers = n_layers

        # Encoder: LSTM → latent
        self.encoder_lstm = nn.LSTM(
            input_dim, hidden_dim, n_layers,
            batch_first=True, dropout=0.1,
        )
        self.encoder_fc = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
        )

        # Decoder: latent → LSTM → reconstruction
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
        )
        self.decoder_lstm = nn.LSTM(
            hidden_dim, hidden_dim, n_layers,
            batch_first=True, dropout=0.1,
        )
        self.output_fc = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        """
        Encode a sequence of signals into a latent twin memory vector.
        x shape: (batch, seq_len, input_dim)
        Returns: latent vector (batch, latent_dim)
        """
        _, (h_n, _) = self.encoder_lstm(x)
        # Use last layer hidden state
        h_last = h_n[-1]  # (batch, hidden_dim)
        latent = self.encoder_fc(h_last)
        return latent

    def decode(self, latent, seq_len):
        """
        Decode latent vector back to a sequence.
        latent shape: (batch, latent_dim)
        Returns: reconstructed sequence (batch, seq_len, input_dim)
        """
        h = self.decoder_fc(latent)  # (batch, hidden_dim)
        # Repeat hidden state for each time step
        h_repeated = h.unsqueeze(1).repeat(1, seq_len, 1)
        output, _ = self.decoder_lstm(h_repeated)
        reconstructed = self.output_fc(output)
        return reconstructed

    def forward(self, x):
        latent = self.encode(x)
        reconstructed = self.decode(latent, x.size(1))
        return reconstructed, latent


# ═══════════════════════════════════════════════════════════
#  Digital Twin Encoder (Main Interface)
# ═══════════════════════════════════════════════════════════
class DigitalTwinEncoder:
    """
    Neural Digital Twin Encoder. Receives stress signals from the
    StressClassifier, stores them in a signal buffer, and uses an
    LSTM Autoencoder to generate a learned twin memory representation.
    """
    def __init__(self, memory_size=100, latent_dim=20, device=None):
        self.memory_size = memory_size
        self.latent_dim = latent_dim
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.twin_memory = deque(maxlen=memory_size)
        self.temporal_patterns = []

        # Neural encoder
        self.autoencoder = TwinAutoencoder(
            input_dim=5, hidden_dim=32, latent_dim=latent_dim, n_layers=2
        ).to(self.device)
        self.is_trained = False
        self.is_training = False
        self._lock = threading.Lock()

    def add_signal(self, stress_signal, timestamp=None):
        """
        Add stress signal to twin memory buffer.
        stress_signal: dict with stress_intensity, confidence, signal
        """
        memory_entry = {
            'timestamp': timestamp or pd.Timestamp.now(),
            'stress_intensity': stress_signal.get('stress_intensity', 0),
            'signal': stress_signal.get('signal', [0, 0, 0, 0]),
            'confidence': stress_signal.get('confidence', 0.5),
        }
        self.twin_memory.append(memory_entry)

    def _signals_to_tensor(self):
        """Convert signal buffer to tensor for the autoencoder."""
        if len(self.twin_memory) == 0:
            return None

        sequences = []
        for entry in self.twin_memory:
            # 5-dim feature: 4 signal channels + confidence
            feat = entry['signal'] + [entry['confidence']]
            sequences.append(feat)

        arr = np.array(sequences, dtype=np.float32)
        # Shape: (1, seq_len, 5) — single batch, variable length
        return torch.FloatTensor(arr).unsqueeze(0).to(self.device)

    def _train_autoencoder(self, epochs=20, lr=0.002):
        """Train the autoencoder on current memory buffer."""
        with self._lock:
            if self.is_trained:
                return

            self.is_training = True
            tensor = self._signals_to_tensor()
            if tensor is None or tensor.size(1) < 3:
                self.is_training = False
                return

            # Data augmentation: create sub-sequences of varying lengths
            seq_len = tensor.size(1)
            augmented = []
            for _ in range(50):
                start = np.random.randint(0, max(1, seq_len - 3))
                end = np.random.randint(start + 3, seq_len + 1)
                sub = tensor[:, start:end, :]
                augmented.append(sub)

            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.autoencoder.parameters(), lr=lr)

            self.autoencoder.train()
            for epoch in range(epochs):
                total_loss = 0
                for sub_seq in augmented:
                    optimizer.zero_grad()
                    reconstructed, latent = self.autoencoder(sub_seq)
                    loss = criterion(reconstructed, sub_seq)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

            self.is_trained = True
            self.is_training = False

    def get_memory_state(self):
        """Get current state of twin memory"""
        if len(self.twin_memory) == 0:
            return {
                'total_entries': 0,
                'recent_signals': [],
                'average_stress': 0,
                'stress_trend': "no_data",
            }

        return {
            'total_entries': len(self.twin_memory),
            'recent_signals': list(self.twin_memory)[-10:],
            'average_stress': np.mean([m['stress_intensity'] for m in self.twin_memory]),
            'stress_trend': self._calculate_trend(),
        }

    def _calculate_trend(self):
        """Calculate if stress is increasing, stable, or decreasing"""
        if len(self.twin_memory) < 5:
            return "insufficient_data"

        recent = [m['stress_intensity'] for m in list(self.twin_memory)[-5:]]

        if recent[-1] > recent[0] + 0.5:
            return "increasing"
        elif recent[-1] < recent[0] - 0.5:
            return "decreasing"
        else:
            return "stable"

    def encode_memory_for_prediction(self):
        """
        Encode twin memory into a learned latent vector using the
        LSTM Autoencoder. Returns a 20-dim feature vector.
        """
        if len(self.twin_memory) < 3:
            return np.array([1.5, 0.5, 2.0, 1.0] + [0] * (self.latent_dim - 4))

        # Train autoencoder on current buffer if not already trained
        if not self.is_trained and not self.is_training:
            self._train_autoencoder()

        if self.is_training:
            with self._lock:
                pass

        # Encode the full memory sequence
        tensor = self._signals_to_tensor()
        self.autoencoder.eval()
        with torch.no_grad():
            latent = self.autoencoder.encode(tensor)  # (1, latent_dim)

        return latent.cpu().numpy().flatten()

    def get_memory_summary(self):
        """Return formatted summary for dashboard display"""
        state = self.get_memory_state()
        trend = state['stress_trend']
        trend_icon = {"increasing": "📈", "decreasing": "📉", "stable": "➡️"}.get(trend, "❓")
        trend_color = {"increasing": "#f56565", "decreasing": "#48bb78", "stable": "#ed8936"}.get(trend, "#a0aec0")
        return {
            'entries': state['total_entries'],
            'capacity': self.memory_size,
            'avg_stress': round(state['average_stress'], 2),
            'trend': trend,
            'trend_icon': trend_icon,
            'trend_color': trend_color,
            'utilization': round(state['total_entries'] / self.memory_size * 100, 1),
        }