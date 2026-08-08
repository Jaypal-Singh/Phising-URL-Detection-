"""
Anomaly Detection Feature Generation Module
============================================

Generates supplementary anomaly detection features from lexical URL features:
1. Isolation Forest  → continuous anomaly score
2. One-Class SVM     → binary anomaly flag (trained on legitimate URLs only)
3. Autoencoder       → reconstruction_error, encoded_feature_variability, loss_gradient
4. Z-Score           → statistical outlier score (max abs Z-score per sample)

These features are designed to be fused with BERT+LSTM embeddings in the
final feature fusion layer, as described in the project architecture
(ref: NomuIIa, 2024).

Usage:
    generator = AnomalyFeatureGenerator()
    generator.fit(df)
    anomaly_features = generator.transform(df)
    generator.save_models("models/anomaly_detection")
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from src.logging.logger import logging
from src.exceptions.exception import CustomException


# ============================================================
# Autoencoder Architecture
# ============================================================

class URLAutoencoder(nn.Module):
    """Autoencoder for URL feature anomaly detection.

    Architecture:
        Encoder: input_dim → 64 → 32 → latent_dim
        Decoder: latent_dim → 32 → 64 → input_dim

    Trained on legitimate URLs only. Phishing URLs produce
    higher reconstruction errors since the model has never
    learned to reconstruct their feature patterns.
    """

    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        """Return latent representation only."""
        return self.encoder(x)


# ============================================================
# Anomaly Feature Generator
# ============================================================

class AnomalyFeatureGenerator:
    """Generates anomaly detection features from lexical URL features.

    Fits three anomaly detection models and a Z-score baseline, then
    produces six supplementary features per URL sample:

        isolation_forest_anomaly_score   (float, higher = more anomalous)
        one_class_svm_anomaly_flag       (int, 1 = anomaly)
        statistical_outlier_score        (float, max abs Z-score)
        reconstruction_error             (float, AE MSE per sample)
        encoded_feature_variability      (float, latent-vector variance)
        loss_gradient                    (float, gradient norm of loss w.r.t. input)

    Parameters
    ----------
    random_state : int
        Seed for reproducibility.
    latent_dim : int
        Autoencoder bottleneck dimensionality.
    ae_epochs : int
        Number of autoencoder training epochs.
    ae_batch_size : int
        Batch size for autoencoder training.
    ae_lr : float
        Learning rate for autoencoder.
    svm_subsample : int
        Max number of legitimate samples to train OC-SVM on (it is O(n²–n³)).
    device : str or None
        PyTorch device; auto-detects CUDA if None.
    """

    # Columns that are NOT numeric features
    NON_FEATURE_COLS = ['url', 'label', 'hostname', 'path']

    def __init__(
        self,
        random_state=42,
        latent_dim=16,
        ae_epochs=50,
        ae_batch_size=256,
        ae_lr=1e-3,
        svm_subsample=50000,
        device=None,
    ):
        self.random_state = random_state
        self.latent_dim = latent_dim
        self.ae_epochs = ae_epochs
        self.ae_batch_size = ae_batch_size
        self.ae_lr = ae_lr
        self.svm_subsample = svm_subsample
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        self.scaler = StandardScaler()
        self.isolation_forest = None
        self.one_class_svm = None
        self.autoencoder = None
        self.feature_columns = None
        self.training_mean = None
        self.training_std = None
        self.ae_train_losses = []

    # ----------------------------------------------------------
    # Public helpers
    # ----------------------------------------------------------

    @staticmethod
    def get_feature_columns(df):
        """Return list of numeric feature column names (excludes strings & label)."""
        return [
            col for col in df.columns
            if col not in AnomalyFeatureGenerator.NON_FEATURE_COLS
            and df[col].dtype in ('int64', 'float64', 'int32', 'float32')
        ]

    # ----------------------------------------------------------
    # fit
    # ----------------------------------------------------------

    def fit(self, df, label_col='label', legitimate_label=0):
        """Fit all anomaly detection models.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain feature columns + `label_col`.
        label_col : str
            Column name for ground-truth labels.
        legitimate_label : int
            The label value for legitimate (benign) URLs.
        """
        try:
            logging.info("Starting anomaly detection model training")

            # Identify feature columns
            self.feature_columns = self.get_feature_columns(df)
            logging.info(
                f"Using {len(self.feature_columns)} features: {self.feature_columns}"
            )

            X_all = df[self.feature_columns].values.astype(np.float32)
            X_legit = (
                df[df[label_col] == legitimate_label][self.feature_columns]
                .values.astype(np.float32)
            )

            logging.info(
                f"Total samples: {len(X_all)}, Legitimate samples: {len(X_legit)}"
            )

            # Scale features
            self.scaler.fit(X_all)
            X_all_scaled = self.scaler.transform(X_all).astype(np.float32)
            X_legit_scaled = self.scaler.transform(X_legit).astype(np.float32)

            # Store scaling stats for Z-score computation
            self.training_mean = X_all_scaled.mean(axis=0)
            self.training_std = X_all_scaled.std(axis=0)

            # 1. Isolation Forest (all data)
            self._fit_isolation_forest(X_all_scaled)

            # 2. One-Class SVM (legitimate only)
            self._fit_one_class_svm(X_legit_scaled)

            # 3. Autoencoder (legitimate only)
            self._fit_autoencoder(X_legit_scaled)

            logging.info("All anomaly detection models trained successfully")

        except Exception as e:
            raise CustomException(e, sys)

    # ----------------------------------------------------------
    # Private fit helpers
    # ----------------------------------------------------------

    def _fit_isolation_forest(self, X_scaled):
        """Train Isolation Forest on all data."""
        logging.info("Training Isolation Forest (n_estimators=200) ...")
        self.isolation_forest = IsolationForest(
            n_estimators=200,
            contamination='auto',
            max_samples='auto',
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.isolation_forest.fit(X_scaled)
        logging.info("Isolation Forest trained")

    def _fit_one_class_svm(self, X_legit_scaled):
        """Train One-Class SVM on legitimate URLs only."""
        logging.info("Training One-Class SVM ...")

        # Subsample — OC-SVM does not scale to >50 K rows
        if len(X_legit_scaled) > self.svm_subsample:
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(
                len(X_legit_scaled), self.svm_subsample, replace=False
            )
            X_train = X_legit_scaled[idx]
            logging.info(
                f"Subsampled {self.svm_subsample} from "
                f"{len(X_legit_scaled)} legitimate URLs for OC-SVM"
            )
        else:
            X_train = X_legit_scaled

        self.one_class_svm = OneClassSVM(
            kernel='rbf',
            gamma='scale',
            nu=0.05,  # expected outlier fraction within legitimate data
        )
        self.one_class_svm.fit(X_train)
        logging.info("One-Class SVM trained")

    def _fit_autoencoder(self, X_legit_scaled):
        """Train Autoencoder on legitimate URLs only."""
        logging.info(f"Training Autoencoder on {self.device} ...")

        input_dim = X_legit_scaled.shape[1]
        self.autoencoder = URLAutoencoder(input_dim, self.latent_dim).to(self.device)

        dataset = TensorDataset(torch.FloatTensor(X_legit_scaled))
        dataloader = DataLoader(
            dataset, batch_size=self.ae_batch_size, shuffle=True, drop_last=True
        )

        optimizer = optim.Adam(
            self.autoencoder.parameters(), lr=self.ae_lr, weight_decay=1e-5
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5, min_lr=1e-6
        )
        criterion = nn.MSELoss()

        self.ae_train_losses = []
        self.autoencoder.train()

        for epoch in range(self.ae_epochs):
            epoch_loss = 0.0
            n_batches = 0

            for (batch,) in dataloader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                reconstructed = self.autoencoder(batch)
                loss = criterion(reconstructed, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            self.ae_train_losses.append(avg_loss)
            scheduler.step(avg_loss)

            if (epoch + 1) % 10 == 0:
                lr = optimizer.param_groups[0]['lr']
                logging.info(
                    f"  AE Epoch {epoch + 1:3d}/{self.ae_epochs}  "
                    f"Loss: {avg_loss:.6f}  LR: {lr:.2e}"
                )

        logging.info(
            f"Autoencoder trained. Final loss: {self.ae_train_losses[-1]:.6f}"
        )

    # ----------------------------------------------------------
    # transform
    # ----------------------------------------------------------

    def transform(self, df):
        """Generate anomaly features for every row in *df*.

        Returns
        -------
        pd.DataFrame
            Six new columns aligned to `df.index`.
        """
        try:
            X = df[self.feature_columns].values.astype(np.float32)
            X_scaled = self.scaler.transform(X).astype(np.float32)

            features = {}

            # 1. Isolation Forest anomaly score
            features['isolation_forest_anomaly_score'] = (
                self._compute_if_scores(X_scaled)
            )
            logging.info("Isolation Forest scores computed")

            # 2. One-Class SVM anomaly flag
            features['one_class_svm_anomaly_flag'] = (
                self._compute_svm_flags(X_scaled)
            )
            logging.info("One-Class SVM flags computed")

            # 3. Statistical outlier score
            features['statistical_outlier_score'] = (
                self._compute_z_scores(X_scaled)
            )
            logging.info("Statistical outlier scores computed")

            # 4-6. Autoencoder features
            ae_features = self._compute_ae_features(X_scaled)
            features.update(ae_features)
            logging.info("Autoencoder features computed")

            return pd.DataFrame(features, index=df.index)

        except Exception as e:
            raise CustomException(e, sys)

    # ----------------------------------------------------------
    # Private transform helpers
    # ----------------------------------------------------------

    def _compute_if_scores(self, X_scaled):
        """Higher = more anomalous (negated decision_function)."""
        return -self.isolation_forest.decision_function(X_scaled)

    def _compute_svm_flags(self, X_scaled):
        """1 = anomaly, 0 = normal."""
        preds = self.one_class_svm.predict(X_scaled)
        return (preds == -1).astype(int)

    def _compute_z_scores(self, X_scaled):
        """Max absolute Z-score across all features per sample."""
        z = np.abs((X_scaled - self.training_mean) / (self.training_std + 1e-8))
        return z.max(axis=1)

    def _compute_ae_features(self, X_scaled):
        """Compute reconstruction error, latent variance, gradient norm."""
        self.autoencoder.eval()

        X_tensor = torch.FloatTensor(X_scaled).to(self.device)

        # --- reconstruction_error (MSE per sample) ---
        with torch.no_grad():
            reconstructed = self.autoencoder(X_tensor)
            reconstruction_error = (
                ((X_tensor - reconstructed) ** 2).mean(dim=1).cpu().numpy()
            )

        # --- encoded_feature_variability (variance of latent vector per sample) ---
        with torch.no_grad():
            latent = self.autoencoder.encode(X_tensor)
            encoded_feature_variability = latent.var(dim=1).cpu().numpy()

        # --- loss_gradient (‖∂L/∂x‖₂ per sample — gradient norm) ---
        gradient_norms = []
        batch_size = 1024

        for i in range(0, len(X_scaled), batch_size):
            batch = torch.FloatTensor(X_scaled[i : i + batch_size]).to(self.device)
            batch.requires_grad_(True)

            recon = self.autoencoder(batch)
            loss = ((batch - recon) ** 2).mean(dim=1).sum()
            loss.backward()

            grad_norm = batch.grad.norm(dim=1).detach().cpu().numpy()
            gradient_norms.append(grad_norm)

            self.autoencoder.zero_grad()

        loss_gradient = np.concatenate(gradient_norms)

        return {
            'reconstruction_error': reconstruction_error,
            'encoded_feature_variability': encoded_feature_variability,
            'loss_gradient': loss_gradient,
        }

    # ----------------------------------------------------------
    # Persistence
    # ----------------------------------------------------------

    def save_models(self, save_dir):
        """Persist all fitted models, scaler and metadata."""
        os.makedirs(save_dir, exist_ok=True)

        with open(os.path.join(save_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)

        with open(os.path.join(save_dir, 'isolation_forest.pkl'), 'wb') as f:
            pickle.dump(self.isolation_forest, f)

        with open(os.path.join(save_dir, 'one_class_svm.pkl'), 'wb') as f:
            pickle.dump(self.one_class_svm, f)

        torch.save(
            {
                'model_state_dict': self.autoencoder.state_dict(),
                'input_dim': self.autoencoder.encoder[0].in_features,
                'latent_dim': self.latent_dim,
                'train_losses': self.ae_train_losses,
            },
            os.path.join(save_dir, 'autoencoder.pth'),
        )

        metadata = {
            'feature_columns': self.feature_columns,
            'training_mean': self.training_mean.tolist(),
            'training_std': self.training_std.tolist(),
            'random_state': self.random_state,
        }
        with open(os.path.join(save_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)

        logging.info(f"All anomaly models saved to {save_dir}")

    def load_models(self, save_dir):
        """Load previously saved models."""
        with open(os.path.join(save_dir, 'metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
        self.feature_columns = metadata['feature_columns']
        self.training_mean = np.array(metadata['training_mean'])
        self.training_std = np.array(metadata['training_std'])
        self.random_state = metadata['random_state']

        with open(os.path.join(save_dir, 'scaler.pkl'), 'rb') as f:
            self.scaler = pickle.load(f)

        with open(os.path.join(save_dir, 'isolation_forest.pkl'), 'rb') as f:
            self.isolation_forest = pickle.load(f)

        with open(os.path.join(save_dir, 'one_class_svm.pkl'), 'rb') as f:
            self.one_class_svm = pickle.load(f)

        checkpoint = torch.load(
            os.path.join(save_dir, 'autoencoder.pth'),
            map_location=self.device,
            weights_only=False,
        )
        self.autoencoder = URLAutoencoder(
            checkpoint['input_dim'], checkpoint['latent_dim']
        ).to(self.device)
        self.autoencoder.load_state_dict(checkpoint['model_state_dict'])
        self.ae_train_losses = checkpoint['train_losses']

        logging.info(f"All anomaly models loaded from {save_dir}")
