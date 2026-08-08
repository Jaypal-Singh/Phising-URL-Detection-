"""
04_anomaly_detection.py
=======================
Phase 4: Anomaly Detection Feature Generation

This script trains anomaly detection models (Isolation Forest, One-Class SVM,
Autoencoder) on the extracted lexical URL features and generates supplementary
anomaly features that will later be fused with BERT+LSTM embeddings.

Input:  data/preprocessed_data/features_extracted.csv
Output: data/preprocessed_data/features_with_anomaly.csv
        models/anomaly_detection/ (saved models)
        outputs/ (visualizations)

Run from project root:
    python notebooks/04_anomaly_detection.py
"""

import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score

from src.components.anomaly_detection import AnomalyFeatureGenerator
from src.logging.logger import logging


def main():
    # ============================================================
    # 1. Load Data
    # ============================================================
    print("=" * 65)
    print("  PHASE 4: ANOMALY DETECTION FEATURE GENERATION")
    print("=" * 65)

    DATA_PATH = os.path.join("data", "preprocessed_data", "features_extracted.csv")
    OUTPUT_PATH = os.path.join("data", "preprocessed_data", "features_with_anomaly.csv")
    MODEL_DIR = os.path.join("models", "anomaly_detection")
    OUTPUT_DIR = "outputs"

    print(f"\n[*] Loading data from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    print(f"   Shape:  {df.shape}")
    print(f"   Labels: {dict(df['label'].value_counts())}")

    # ============================================================
    # 2. Initialize and Train Anomaly Models
    # ============================================================
    print("\n" + "=" * 65)
    print("  TRAINING ANOMALY DETECTION MODELS")
    print("=" * 65)

    generator = AnomalyFeatureGenerator(
        random_state=42,
        latent_dim=16,
        ae_epochs=50,
        ae_batch_size=256,
        ae_lr=1e-3,
        svm_subsample=50000,
    )

    feature_cols = generator.get_feature_columns(df)
    print(f"\n[>] Device:           {generator.device}")
    print(f"[>] Input features:   {len(feature_cols)}")
    print(f"[>] AE latent dim:    {generator.latent_dim}")
    print(f"[>] AE epochs:        {generator.ae_epochs}")
    print(f"[>] OC-SVM subsample: {generator.svm_subsample}")

    print("\n[...] Training ... (this may take a few minutes)\n")
    generator.fit(df)
    print("\n[OK] All models trained!")

    # ============================================================
    # 3. Generate Anomaly Features
    # ============================================================
    print("\n" + "=" * 65)
    print("  GENERATING ANOMALY FEATURES")
    print("=" * 65)

    anomaly_features = generator.transform(df)

    print(f"\n   Generated columns: {list(anomaly_features.columns)}")
    print(f"   Shape:             {anomaly_features.shape}")

    # ============================================================
    # 4. Merge with Original Data
    # ============================================================
    df_augmented = pd.concat([df, anomaly_features], axis=1)
    print(f"\n[+] Augmented dataset: {df_augmented.shape}")
    print(f"    Old columns: {df.shape[1]} -> New columns: {df_augmented.shape[1]} (+{anomaly_features.shape[1]} anomaly)")

    # ============================================================
    # 5. Evaluate Anomaly Detectors (Standalone Performance)
    # ============================================================
    print("\n" + "=" * 65)
    print("  STANDALONE ANOMALY DETECTOR PERFORMANCE")
    print("=" * 65)

    y_true = df['label'].values

    results = {}
    for col in anomaly_features.columns:
        try:
            auc = roc_auc_score(y_true, anomaly_features[col])
            results[col] = auc
        except ValueError:
            results[col] = float('nan')

    print(f"\n   {'Feature':<40s} {'ROC-AUC':>8s}")
    print("   " + "-" * 50)
    for feat, auc in sorted(results.items(), key=lambda x: -x[1]):
        marker = "[*]" if auc > 0.60 else "   "
        print(f"   {marker} {feat:<38s} {auc:>8.4f}")

    # ============================================================
    # 6. Visualizations
    # ============================================================
    print("\n" + "=" * 65)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 65)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 6a. Anomaly feature distributions ---
    anomaly_cols = list(anomaly_features.columns)
    n_cols = len(anomaly_cols)
    n_rows = (n_cols + 2) // 3

    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5 * n_rows))
    fig.suptitle(
        'Anomaly Feature Distributions: Phishing vs Legitimate',
        fontsize=15, fontweight='bold', y=1.01,
    )

    for i, col in enumerate(anomaly_cols):
        ax = axes.flat[i]
        for label, name, color in [(0, 'Legitimate', '#2ecc71'), (1, 'Phishing', '#e74c3c')]:
            data = anomaly_features.loc[df['label'] == label, col]
            ax.hist(data, bins=60, alpha=0.55, label=name, color=color, density=True)
        ax.set_title(col.replace('_', ' ').title(), fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    # Hide unused subplots
    for j in range(n_cols, len(axes.flat)):
        axes.flat[j].set_visible(False)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'anomaly_feature_distributions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")

    # --- 6b. Correlation matrix ---
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_data = pd.concat([anomaly_features, df['label']], axis=1)
    corr = corr_data.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, annot=True, fmt='.3f', cmap='RdYlBu_r', center=0,
        mask=mask, ax=ax, square=True, linewidths=0.5,
    )
    ax.set_title('Anomaly Features - Correlation Matrix', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'anomaly_features_correlation.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")

    # --- 6c. Autoencoder training loss ---
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(generator.ae_train_losses, linewidth=2, color='#3498db')
    ax.fill_between(
        range(len(generator.ae_train_losses)),
        generator.ae_train_losses,
        alpha=0.15, color='#3498db',
    )
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title('Autoencoder Training Loss Curve', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'autoencoder_training_loss.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   [SAVED] {path}")

    # ============================================================
    # 7. Save Results
    # ============================================================
    print("\n" + "=" * 65)
    print("  SAVING RESULTS")
    print("=" * 65)

    df_augmented.to_csv(OUTPUT_PATH, index=False)
    print(f"\n   [SAVED] Dataset:  {OUTPUT_PATH}  ({df_augmented.shape})")

    generator.save_models(MODEL_DIR)
    print(f"   [SAVED] Models:   {MODEL_DIR}/")

    # ============================================================
    # 8. Summary
    # ============================================================
    print("\n" + "=" * 65)
    print("  SUMMARY STATISTICS")
    print("=" * 65)
    print(anomaly_features.describe().round(4).to_string())

    print("\n" + "=" * 65)
    print("  [DONE] PHASE 4 COMPLETE")
    print(f"  Features: {df.shape[1]} -> {df_augmented.shape[1]} (+{anomaly_features.shape[1]} anomaly)")
    print(f"  Next step: Phase 5 - BERT tokenization + fine-tuning")
    print("=" * 65)


if __name__ == '__main__':
    main()
